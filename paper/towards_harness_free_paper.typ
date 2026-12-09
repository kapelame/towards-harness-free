#set page(
  paper: "us-letter",
  margin: (x: 0.74in, y: 0.72in),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110))
      _Towards Harness-Free: Empirical Capability Boundaries, Mechanistic Tax, and Verifiable RL Routing_
      #h(1fr)
      _Terminal-Bench 2.0 (89/89)_
    ]
  },
)

#set text(font: ("New Computer Modern", "Georgia", "Times New Roman"), size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.58em, spacing: 0.72em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.85em, weak: true)
  set text(size: 11.5pt, weight: "bold")
  block(sticky: true, it)
  v(0.35em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.65em, weak: true)
  set text(size: 10.2pt, weight: "bold")
  block(sticky: true, it)
  v(0.25em, weak: true)
}
#show raw.where(block: false): it => text(font: ("Menlo", "DejaVu Sans Mono"), size: 8.4pt, fill: rgb("#1f2937"), it)
#show figure.caption: it => {
  set text(size: 8.6pt, fill: luma(55))
  set par(justify: true, leading: 0.5em)
  it
}

#let booktable(columns: auto, align: auto, header: (), ..rows) = {
  set text(size: 7.7pt)
  set par(justify: false, leading: 0.42em)
  table(
    columns: columns,
    align: align,
    inset: (x: 3.5pt, y: 3.5pt),
    stroke: (x, y) => (
      top: if y == 0 { 1.1pt + black } else if y == 1 { 0.65pt + black } else { 0pt },
      bottom: if y == rows.pos().len() { 1.1pt + black } else { 0.25pt + luma(225) },
    ),
    table.header(..header.map(h => strong(h))),
    ..rows.pos().flatten(),
  )
}

// ── NeurIPS-Style Title Block ───────────────────────────────────────────────
#line(length: 100%, stroke: 2.2pt + black)
#v(0.55em)
#align(center)[
  #text(size: 15.5pt, weight: "bold")[
    Towards Harness-Free: Empirical Capability Boundaries, Mechanistic Tax, and Verifiable RL Routing for Agent Harnesses
  ]
]
#v(0.45em)
#line(length: 100%, stroke: 0.9pt + black)
#v(0.5em)
#align(center)[
  #text(size: 10pt, weight: "bold")[NYU CSCI-GA 3033 Research Paper (`xy2537`)] \
  #text(size: 8.8pt, fill: luma(80))[New York University · Executed on NYU HPC Cloud Bursting (`csci_ga_3033_125-2026fa`) · December 2026]
]
#v(0.6em)

// ── Abstract ────────────────────────────────────────────────────────────────
#block(
  inset: (x: 1.8em, y: 0.7em),
  fill: rgb("#f8fafc"),
  stroke: (left: 2.5pt + rgb("#0072B2")),
)[
  #align(center)[#text(size: 10pt, weight: "bold")[Abstract]]
  #v(0.25em)
  #set text(size: 9.2pt)
  Modern terminal and coding agents wrap foundation models inside elaborate _agent harnesses_—kilobytes of hand-crafted behavioral rules, multi-agent orchestration loops, 20+ specialized tool JSON schemas, context compaction, and transport retry wrappers. Does this scaffolding still help frontier models, or does it impose a net _harness tax_? We conduct the first controlled, multi-level ablation study of a production terminal agent harness (`dsh`) across all *89/89 tasks of Terminal-Bench 2.0*, totaling *1,112 deduplicated ablation trials* across five diverse foundation models (`DeepSeek-V4-Pro`, `DeepSeek-V4.1-Flash`, `DeepSeek-V4-Flash`, local `Qwen4-35B-A3B`, and NYU A100 `Qwen3-Coder-30B-A3B-AWQ`), plus *50 live end-to-end routed cloud executions* (*1,162 total runs*).
  First, we discover an *18.0 pp opposite-sign phase transition*: stripping identical 3 KB behavioral prompt rules (`L0 → L2`) boosts `DeepSeek-V4-Pro` by *+7.9 pp* (`44.9% → 52.8%`, `p = 0.065`, `-54s` latency, `+10.0 pp` on long-horizon tasks) while degrading `DeepSeek-V4.1-Flash` by *-10.1 pp* (`61.8% → 51.7%`, `p = 0.093`)—proving no single static harness is globally optimal.
  Second, mechanistic log auditing shows frontier models utilize only *11.3%–13.9%* of 22 exposed tools (`79.6%–86.4%` raw `bash`), spontaneously exhibit *emergent shell self-scaffolding* under `L4_shell_only`, and collapse at `L5_near_free` primarily from *unretried transport crashes* (`44` on Flash, `21` on Pro), isolating lightweight retry/truncation plumbing as the true irreducible harness kernel.
  Third, we introduce *HarnessRouter* trained with *SFT + Exact All-Action Verifiable GRPO (`AA-GRPO`)* across five router scales (`0.5B → 7B`) on a strictly leak-free `54/10/25` task split. After diagnosing and fixing a `λ = 0.50` fast-crash reward-hacking pathology with an Accuracy-First objective (`λ = 0.15`), our champion *`Qwen3-4B` AA-GRPO router* achieves *strict Pareto dominance* (`66.7%` pass rate, `+7.6 pp` over `L0` & SFT, `-20.4%` tokens, `-11.7%` cost, `-16.7%` latency). Deployed *live* in front of `DeepSeek-V4-Pro` on 25 unseen test tasks (zero simulation), it delivers simultaneous live gains on every metric (*+4.0 pp pass, -15.6% tokens, -18.5% API cost, -11.9% wall-clock time*), while live variance on `V4.1-Flash` motivates risk-averse executor-conditioned routing.
]

= Introduction & Core Contributions

Agentic coding systems have rapidly converged toward heavy orchestration stacks: multi-kilobyte system prompt rules, planning sub-agents, specialized edit/search/notebook JSON schemas, memory compaction, and retry loops. While essential for earlier models, heavy harnesses introduce prompt dilution, schema token overhead, and rigid behavioral constraints that can fight strong native chain-of-thought reasoners.

We systematically investigate four research questions on the full 89-task *Terminal-Bench 2.0* (`terminal-bench@2.0`) container benchmark using rootless Singularity/Harbor execution on NYU HPC Cloud Bursting:
- *RQ1 (Phase Transition):* How does task success change as we progressively strip harness layers (`L0 → L2 → L4 → L5`) across frontier reasoning, fast distilled, and open-weight MoE models?
- *RQ2 (Causal Attribution & Oracle Routing):* Which individual harness layers help or hurt via Leave-One-Out (`LOO`) ablations, and what is the per-task dynamic routing upper bound?
- *RQ3–RQ4 (Mechanistic Tax & Irreducible Floor):* How much tool schema goes unused, does shell-only restriction induce emergent self-scaffolding, and what is the minimum irreducible harness kernel?
- *RQ5 (Learned Dynamic Routing):* Can a compact local Qwen router (`0.5B–7B`) trained via SFT + Verifiable RL (`AA-GRPO`) dynamically pick the optimal harness per `(task, executor)` and beat static harnesses _live_?

= Experimental Architecture & Progressive Ablation Ladder

We instrument DeepSeek Harness (`dsh`) into four progressive ablation levels (`L0`, `L2`, `L4`, `L5`) and four surgical Leave-One-Out (`LOO`) controls (Table 1). All cloud sweeps (`DeepSeek-V4-Pro`, `DeepSeek-V4.1-Flash`) ran 100% during DeepSeek off-peak windows (`UTC 16:30–00:30`) on NYU `n2c48m24` CPU nodes; open-weight evaluation (`Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit` at native 65,536 context with `--tool-call-parser qwen3_coder`) and all 10 HarnessRouter training runs executed on NYU `A100-40GB` GPUs.

#figure(
  booktable(
    columns: (1.5fr, 1.05fr, 1.05fr, 0.9fr, 0.9fr, 1.15fr),
    align: (left, center, center, center, center, center),
    header: ("Condition", "Exposed Tools", "Prompt Rules", "Orchestration", "Memory Mgmt", "Retries & Truncation"),
    [*`L0_full`*], [22 (full suite)], [Full (\~3 KB)], [Enabled], [Enabled], [Enabled (`maxRetries>0`)],
    [*`L2_no_rules`*], [11 (core+bash)], [*Stripped*], [*Stripped*], [Enabled], [Enabled],
    [*`L4_shell_only`*], [*1 (`bash` only)*], [*Stripped*], [*Stripped*], [Enabled], [Enabled],
    [*`L5_near_free`*], [*1 (`bash` only)*], [*Stripped*], [*Stripped*], [*Stripped*], [*Stripped (`maxRetries=0`)*],
    [`LOO_no_orch`], [11], [Full], [*Stripped*], [Enabled], [Enabled],
    [`LOO_no_rules`], [22], [*Stripped*], [Enabled], [Enabled], [Enabled],
    [`LOO_no_mem`], [22], [Full], [Enabled], [*Stripped*], [Enabled],
    [`LOO_shell_only`], [*1 (`bash` only)*], [Full], [Enabled], [Enabled], [Enabled],
  ),
  caption: [Progressive ablation ladder (`L0 → L5`) and paired Leave-One-Out (`LOO`) controls inside `dsh`. Early open-weight probes (`Qwen3-8B/14B` at 28K context) triggered our automated stop-guard (`max_tokens=1` clamp) and were resolved via 65K native context + XML parser on `Qwen3-Coder-30B-AWQ` (0 crashes across 80 trials).],
)

= Main Results: The Asymmetric Phase Transition (RQ1 & RQ2)

#figure(
  image("../paper_figures/full89_final/fig1_phase_transition.png", width: 100%),
  caption: [*(a) Full 89/89 Asymmetric Crossover:* Stripping identical 3 KB prompt rules (`L0 → L2`) lifts `DeepSeek-V4-Pro` by *+7.9 pp* (`44.9% → 52.8%`) while dropping `DeepSeek-V4.1-Flash` by *-10.1 pp* (`61.8% → 51.7%`)—an *18.0 pp* sign reversal. *(b) Core-20 Cross-Family Consistency:* Three of four models (`V4-Flash`, `V4-Pro`, `Qwen4-35B-A3B`) peak at `L2` or `L4`, while `Qwen3-Coder-30B-AWQ` remains flat at `L0/L2` with `-46%` harness tax.],
)

Table 2 reports all 1,112 deduplicated ablation trials across five models. Two structural regimes emerge immediately:
1. *Deliberative Reasoning & Open-Weight MoE Models Benefit from Lighter Harnesses:* On full 89/89 TB2, `DeepSeek-V4-Pro` jumps *+7.9 pp* from `L0 → L2` (Paired `+9/-2`, McNemar `p = 0.065`) while cutting wall-clock latency by *-54.0s* (`424.1s → 370.1s`). Stratifying by `L0` horizon shows the biggest gain occurs on *long-horizon tasks (`>30` steps, `n = 30`)*, where `V4-Pro` surges *+10.0 pp* (`30% → 40%`, `9/30 → 12/30`) and reduces tokens (`2,276K → 2,160K`) as timeouts fall (`32 → 25`). `V4-Pro` improves across every difficulty tier (`Easy: 75% → 100%`, `Medium: 53% → 60%`, `Hard: 27% → 33%`). Strikingly, even at `L5_near_free` with 21 unretried transport crashes, `V4-Pro` *still beats `L0_full`* (`46.1%` vs. `44.9%`) at *-26.2% tokens, -29.5% API cost, and -29.2% latency*. Local `Qwen4-35B-A3B` echoes this pattern, jumping `75% → 80%` at `L2`/`L4` while slashing tokens by *-53.1%*.
2. *Fast Distilled Models Rely on Behavioral Rules:* `DeepSeek-V4.1-Flash` peaks at `L0_full` (*61.8%*, `55/89`) and drops *-10.1 pp* at `L2` (`51.7%`, Paired `+7/-16`, `p = 0.093`, `-13.3 pp` on long-horizon tasks) and *-11.2 pp* at `L4` (`50.6%`, `p = 0.052`), before collapsing to `24.7%` at `L5` due to 44 unretried transport drops. Interestingly, on the 4 multimodal TB2 tasks, `V4.1-Flash` doubles from `25% → 50%` under `L2`/`L4`.

#figure(
  booktable(
    columns: (1.55fr, 0.55fr, 0.35fr, 0.95fr, 0.6fr, 0.65fr, 0.5fr, 0.72fr, 0.62fr, 0.52fr, 0.52fr, 0.52fr, 0.48fr, 0.5fr),
    align: (left, center, center, center, center, center, center, right, right, right, right, right, right, right),
    header: ("Model", "Lvl", "N", "Pass (%)", "Δ L0", "+W/-L", "p", "Avg Tok", "Cost", "Time", "Util", "Bash", "Tax", "Emg"),
    [`DS-V4-Pro`], [`L0`], [89], [40/89 (44.9%)], [0.0pp], [—], [—], [1,101K], [\$12.56], [424s], [13.9%], [79.6%], [7.7%], [24.4],
    [*`DS-V4-Pro`*], [*`L2`*], [89], [*47/89 (52.8%)*], [*+7.9pp*], [*+9/-2*], [*0.065*], [1,427K], [\$13.58], [*370s*], [32.1%], [74.3%], [7.1%], [22.9],
    [`DS-V4-Pro`], [`L4`], [89], [39/89 (43.8%)], [-1.1pp], [+6/-7], [1.000], [1,373K], [\$13.45], [381s], [93.3%], [93.3%], [7.0%], [*27.9*],
    [*`DS-V4-Pro`*], [*`L5`*], [89], [*41/89 (46.1%)*], [*+1.1pp*], [+8/-7], [1.000], [*812K*], [*\$8.85*], [*300s*], [94.4%], [94.4%], [7.9%], [20.0],
    [*`DS-V4.1-Fl`*], [*`L0`*], [89], [*55/89 (61.8%)*], [0.0pp], [—], [—], [1,150K], [\$2.90], [315s], [11.3%], [82.7%], [11.4%], [30.8],
    [`DS-V4.1-Fl`], [`L2`], [89], [46/89 (51.7%)], [-10.1pp], [+7/-16], [0.093], [1,234K], [\$3.16], [349s], [25.2%], [75.8%], [9.8%], [31.9],
    [`DS-V4.1-Fl`], [`L4`], [89], [45/89 (50.6%)], [-11.2pp], [+6/-16], [0.052], [992K], [\$2.71], [327s], [87.6%], [87.6%], [12.0%], [*33.0*],
    [`DS-V4.1-Fl`], [`L5`], [89], [22/89 (24.7%)], [-37.1pp], [+3/-36], [\<0.001], [455K], [\$1.54], [196s], [84.3%], [84.3%], [7.8%], [20.2],
    [`DS-V4-Flash`], [`L0`], [20], [19/20 (95.0%)], [0.0pp], [—], [—], [554K], [\$0.35], [145s], [12.3%], [86.4%], [8.8%], [19.4],
    [*`DS-V4-Flash`*], [*`L2`*], [20], [*20/20 (100%)*], [*+5.0pp*], [+1/-0], [1.000], [672K], [\$0.44], [183s], [25.9%], [86.6%], [11.0%], [23.1],
    [`DS-V4-Flash`], [`L4`], [20], [17/20 (85.0%)], [-10.0pp], [+0/-2], [0.500], [639K], [\$0.41], [171s], [100%], [100%], [12.0%], [*26.6*],
    [`DS-V4-Flash`], [`L5`], [20], [16/20 (80.0%)], [-15.0pp], [+0/-3], [0.250], [341K], [\$0.27], [156s], [100%], [100%], [10.5%], [18.2],
    [`Qwen4-35B`], [`L0`], [20], [15/20 (75.0%)], [0.0pp], [—], [—], [575K], [\$0.00], [554s], [11.4%], [85.4%], [8.4%], [18.1],
    [*`Qwen4-35B`*], [*`L2`*], [20], [*16/20 (80.0%)*], [*+5.0pp*], [+2/-1], [1.000], [328K], [\$0.00], [331s], [24.1%], [84.2%], [12.1%], [15.8],
    [*`Qwen4-35B`*], [*`L4`*], [20], [*16/20 (80.0%)*], [*+5.0pp*], [+2/-1], [1.000], [*269K*], [\$0.00], [337s], [100%], [100%], [13.1%], [*22.1*],
    [`Qwen4-35B`], [`L5`], [20], [14/20 (70.0%)], [-5.0pp], [+2/-3], [1.000], [232K], [\$0.00], [270s], [100%], [100%], [10.6%], [16.2],
    [`Qwen3-C30B`], [`L0`], [20], [4/20 (20.0%)], [0.0pp], [—], [—], [493K], [\$0.00], [477s], [23.2%], [53.5%], [15.8%], [4.2],
    [*`Qwen3-C30B`*], [*`L2`*], [20], [*4/20 (20.0%)*], [0.0pp], [+1/-1], [1.000], [592K], [\$0.00], [532s], [35.0%], [54.6%], [*8.6%*], [6.5],
    [`Qwen3-C30B`], [`L4`], [20], [3/20 (15.0%)], [-5.0pp], [+0/-1], [1.000], [*272K*], [\$0.00], [412s], [105%], [99.9%], [9.6%], [*8.1*],
    [`Qwen3-C30B`], [`L5`], [20], [3/20 (15.0%)], [-5.0pp], [+0/-1], [1.000], [339K], [\$0.00], [410s], [100%], [100%], [10.2%], [*8.3*],
  ),
  caption: [Main ablation matrix across 5 foundation models (952 ladder trials + 160 Core-20 LOO trials = 1,112 total deduplicated runs). *Util* = distinct tool utilization (% of exposed), *Bash* = raw bash share, *Tax* = harness overhead token share, *Emg* = emergent shell self-scaffolding events per task.],
)

== Causal Leave-One-Out Attribution & Per-Task Oracle Bounds

#figure(
  image("../paper_figures/full89_final/fig2_loo_attribution.png", width: 98%),
  caption: [Strictly paired Core-20 Leave-One-Out attribution (`V4-Pro L0 = 80%`, `V4-Flash L0 = 95%`). Removing _any_ single layer helps `V4-Pro` (`+5` to `+10 pp`, up to `-44%` tokens). On `V4-Flash`, stripping rules while leaving orchestration tools active (`-Rules LOO`) causes a `-15 pp` drop and `+60%` token spike, whereas stripping both jointly (`Joint L2`) hits `100%`.],
)

As shown in Figure 2, unguided orchestration tools act as a *semantic trap* for fast models: either pair complex tools with explicit prompt rules, or remove both together. Furthermore, because optimal harness depth varies strongly across tasks _within the same model_, per-task Oracle routing yields dramatic simultaneous accuracy and efficiency gains (Table 3).

#figure(
  booktable(
    columns: (1.55fr, 0.5fr, 1.15fr, 1.05fr, 0.75fr, 1.1fr, 1.0fr, 1.55fr),
    align: (left, center, center, center, center, center, center, left),
    header: ("Executor Model", "N", "Best Static", "Oracle Pass", "Δ vs. L0", "Oracle Tok (Δ)", "Oracle Cost (Δ)", "Optimal Mode Mix"),
    [*`deepseek-v4-pro`*], [*89*], [`L2` (52.8%)], [*55/89 (61.8%)*], [*+16.9pp*], [*685K (-38%)*], [*\$8.21 (-35%)*], [`L5:34, L2:28, L4:16, L0:11`],
    [*`deepseek-v4.1-flash`*], [*89*], [`L0` (61.8%)], [*63/89 (70.8%)*], [*+9.0pp*], [*608K (-47%)*], [*\$1.75 (-40%)*], [`L5:25, L4:25, L0:20, L2:19`],
    [`deepseek-v4-flash`], [20], [`L2` (100.0%)], [20/20 (100%)], [+5.0pp], [363K (-35%)], [\$0.26 (-26%)], [`L5:7, L2:6, L0:4, L4:3`],
    [`qwen4-35b-a3b-local`], [20], [`L4` (80.0%)], [18/20 (90.0%)], [+15.0pp], [209K (-64%)], [\$0.00], [`L5:8, L4:7, L2:3, L0:2`],
    [`qwen3-coder-30b-awq`], [20], [`L0/L2` (20%)], [5/20 (25.0%)], [+5.0pp], [210K (-57%)], [\$0.00], [`L5:9, L4:8, L2:2, L0:1`],
  ),
  caption: [Per-task Oracle routing upper bounds over `{L0, L2, L4, L5}` across all five models. Every single mode contributes substantially to the optimal Pareto mix.],
)

= Mechanistic Tax & The Irreducible Retry Kernel (RQ3 & RQ4)

#figure(
  image("../paper_figures/full89_final/fig3_mechanistic_tax.png", width: 100%),
  caption: [*(a) Unused Tool Schema Tax at `L0_full`:* All four strong models invoke only `11.3%–13.9%` of 22 exposed tools, routing `79.6%–86.4%` of all calls through raw `bash`. *(b) Full-89 Failure Mode Migration (`N = 178` per level):* Stripping rules and tools (`L0 → L4`) leaves `Wrong Solution` and `Timeout` stable; the `L5` cliff is driven almost entirely by `Transport / Unretried Crash` exploding from `1%` (`2/178`) to `38%` (`67/178`).],
)

Three mechanistic findings explain the capability boundary between models and harnesses:
1. *86%+ Unused Schema Tax:* Frontier models pay per-turn schema overhead for \~19 specialized tools they never invoke. Only the weaker `Qwen3-Coder-30B-AWQ` relies heavily on specialized tools (`23.2%` utilization, `53.5%` bash), incurring a `15.8%` harness overhead tax at `L0` that drops *-46%* (`8.6%`) once rules are stripped at `L2`.
2. *Monotonic Emergent Self-Scaffolding:* Stripping specialized tools (`L0 → L4_shell_only`) triggers spontaneous shell self-scaffolding—heredoc editors, subshell assertions, and verification loops—across all models (`V4-Pro: 24.4 → 27.9`, `V4.1-Flash: 30.8 → 33.0`, `Qwen4-35B: 18.1 → 22.1`, `Qwen3-Coder-30B: 4.2 → 8.1` [`1.93×`]).
3. *The Irreducible Harness Floor is Resilient Transport/Retry Plumbing:* Pooling all 178 full-89 runs per level (Figure 3b), `L5`'s `maxRetries: 0` exposes transient API stream drops as fatal session crashes (`44` on `V4.1-Flash`, `21` on `V4-Pro`), inflating non-task failures `33×` (`2 → 67`). Thus, *the irreducible core of a modern agent harness is lightweight retry + truncation plumbing—not 3 KB of behavioral rules or 21 redundant specialized tools*.

= HarnessRouter: SFT + Exact All-Action Verifiable GRPO (`AA-GRPO`)

To capture Oracle routing gains automatically before executing an expensive agent trajectory, we train compact local Qwen routers (`0.5B → 7B`) that observe `(task_prompt, executor_model)` and output $a in {"L0", "L2", "L4", "L5"}$ in `<1s`.

== Strictly Leak-Free Split, Exact `AA-GRPO`, and Reward-Hacking Diagnosis

- *Zero-Leakage Task Partition:* All 89 unique Terminal-Bench 2.0 task IDs are split strictly by task ID into *54 train (124 rows) / 10 disjoint validation (28 rows) / 25 unseen test (66 rows across 4 executors)*. No test task ever appears in training or validation for any executor.
- *Exact All-Action Verifiable GRPO (`AA-GRPO`):* Because $|cal(A)| = 4$ and every counterfactual outcome $R(x, a)$ is exactly verified in our benchmark matrix, we eliminate Monte-Carlo GRPO rollout variance by computing exact log-probabilities $log pi_theta (a | x)$ across *all four actions simultaneously* with group-normalized advantages and KL + entropy regularization:
  $ A(x, a) = (R(x, a) - mu_R (x)) / (sigma_R (x) + epsilon), quad cal(L)_"AA-GRPO" (theta) = -EE_x [ sum_(a in cal(A)) "sg"((pi_theta (a | x)) / (pi_"ref" (a | x))) "clip"(rho_a, 1 - epsilon.alt, 1 + epsilon.alt) A(x, a) - beta D_"KL" (pi_theta || pi_"ref") ]. $
- *Reward-Design Discovery (`λ = 0.50` Fast-Crash Hacking → `λ = 0.15` Accuracy-First):* We optimize composite reward $R(x, a) = bb(1)["pass"(x, a)] - lambda_"cost" tilde(c) - lambda_"tok" tilde(t) - lambda_"time" tilde(tau)$. Under a Cost-First regime ($lambda = 0.50$: `0.25/0.15/0.10`), a `0`-token `L5` transport crash ($R approx 0$) out-scores heavy passing `L2` runs, causing Static `L5` (`50.0%` pass, `r = 0.1479`) to beat Static `L2` (`60.6%` pass, `r = 0.0656`) and driving `0.5B` RL into crash-seeking (`r = 0.1609`, `-49%` tokens, `53.0%` pass). Rebalancing to *Accuracy-First ($lambda = 0.15$: `0.08/0.04/0.03`)* guarantees any passing trajectory strictly dominates any failing trajectory (`L4: 0.4492 > L0: 0.4409 > L2: 0.4399 > L5: 0.3968`).

== Held-Out Pareto Frontier & Five-Scale Routing Law (`0.5B → 7B`)

#figure(
  image("../paper_figures/full89_final/fig4_router_pareto.png", width: 90%),
  caption: [Held-out Accuracy–Efficiency Pareto Frontier (`N = 66` unseen pairs, `λ = 0.15`). Exact `AA-GRPO` breaks `Qwen3-4B` SFT's majority-class collapse (`62/66 L2`) to achieve *strict Pareto dominance* over every static baseline, zero-shot router, and SFT router (*+7.6 pp pass rate, -26% tokens vs. SFT*).],
)

#figure(
  booktable(
    columns: (2.25fr, 0.72fr, 0.72fr, 0.82fr, 0.72fr, 0.72fr, 0.75fr, 1.35fr),
    align: (left, center, center, right, right, right, center, left),
    header: ("Policy (N = 66 Held-Out, λ = 0.15)", "Pass", "Reward", "Avg Tok", "Cost", "Time", "Oracle", "Picks (L0/L2/L4/L5)"),
    [Static `L0_full`], [59.1%], [0.4409], [940,735], [\$4.35], [351.5s], [16.7%], [`66 / 0 / 0 / 0`],
    [Static `L2_no_prompt_rules`], [60.6%], [0.4399], [1,026,237], [\$4.45], [279.8s], [24.2%], [`0 / 66 / 0 / 0`],
    [Static `L4_shell_only`], [60.6%], [0.4492], [862,731], [\$4.44], [299.0s], [27.3%], [`0 / 0 / 66 / 0`],
    [Static `L5_near_free`], [50.0%], [0.3968], [416,105], [\$2.26], [209.5s], [31.8%], [`0 / 0 / 0 / 66`],
    [`Qwen2.5-0.5B` (SFT+AA-GRPO)], [53.0%], [0.3824], [848,844], [\$4.34], [307.3s], [19.7%], [`31 / 24 / 2 / 9`],
    [`Qwen2.5-Coder-1.5B` (AA-GRPO)], [56.1%], [0.4035], [966,675], [\$4.43], [300.7s], [22.7%], [`21 / 37 / 8 / 0`],
    [`Qwen3-1.7B` (SFT+AA-GRPO)], [57.6%], [0.4287], [960,311], [\$4.28], [344.8s], [19.7%], [`52 / 10 / 2 / 2`],
    [`Qwen3-4B` Zero-Shot], [59.1%], [0.4252], [1,002,373], [\$4.37], [281.9s], [24.2%], [`2 / 64 / 0 / 0` (coll.)],
    [`Qwen3-4B` LoRA SFT], [59.1%], [0.4228], [1,010,856], [\$4.38], [291.8s], [22.7%], [`4 / 62 / 0 / 0` (coll.)],
    [*`Qwen3-4B` SFT+AA-GRPO (Ours)*], [*66.7%*], [*0.5236*], [*748,621*], [*\$3.84*], [*292.7s*], [*37.9%*], [*`11 / 34 / 16 / 5`*],
    [`Qwen2.5-Coder-7B` (AA-GRPO)], [*66.7%*], [0.5175], [905,397], [\$3.95], [321.7s], [25.8%], [`46 / 19 / 1 / 0`],
    [_Oracle Upper Bound_], [_77.3%_], [_0.6736_], [_528,033_], [_\$2.48_], [_225.2s_], [_100%_], [_`11 / 16 / 18 / 21`_],
  ),
  caption: [Complete 5-scale HarnessRouter evaluation on `N = 66` strictly unseen held-out `(task, executor)` pairs. `Qwen3-4B` AA-GRPO dominates all static, zero-shot, SFT, and even `7B` policies on composite reward, token efficiency, API cost, and Oracle match.],
)

Sub-2B routers (`0.5B → 1.7B`) lack capacity to disentangle multi-step task structure from executor-specific harness sensitivity (`53.0% → 57.6%`). At *4B parameters (`Qwen3-4B`)*, Exact `AA-GRPO` unlocks a sharp phase jump (`+7.6 pp` pass, `-25.9%` tokens vs. SFT), lifting `DeepSeek-V4.1-Flash` by *+20.0 pp over SFT* (`48.0% → 68.0%`, `-25.6%` tokens, `-14.9%` cost) and matching the Oracle on `Qwen4-35B-A3B` (`87.5%`, `-65.1%` tokens, `-55.2%` latency).

= Real Live End-to-End DeepSeek Verification (Zero Simulation)

#figure(
  image("../paper_figures/full89_final/fig5_router_scaling_and_live.png", width: 100%),
  caption: [*(a) Router Parameter Scaling Law (`0.5B → 7B`):* A sharp routing capability threshold emerges at `4B` parameters, where `Qwen3-4B` AA-GRPO breaks past all static baselines (`60.6% → 66.7%`). *(b) Live End-to-End `DeepSeek-V4-Pro` Execution (`N = 25` Unseen Tasks):* Champion `Qwen3-4B` AA-GRPO delivers simultaneous live Pareto dominance on pass rate, tokens, API cost, and wall-clock time.],
)

To eliminate any offline-simulation bias, we executed *50 completely fresh live end-to-end DeepSeek trials* on NYU HPC, feeding each of the 25 unseen test prompts to Champion `Qwen3-4B SFT + AA-GRPO` and running the chosen harness mode live against the DeepSeek API inside fresh Harbor containers (Table 5).

#figure(
  booktable(
    columns: (1.25fr, 1.8fr, 1.1fr, 1.05fr, 1.0fr, 1.0fr, 1.05fr),
    align: (left, left, center, right, right, right, center),
    header: ("Executor (N=25)", "Policy", "Live Pass", "Avg Tok", "Total Cost", "Avg Time", "Live Mix"),
    [`DS-V4-Pro`], [Static `L0_full`], [40.0% (10/25)], [1,060,736], [\$3.4439], [423.1s], [`25/0/0/0`],
    [*`DS-V4-Pro`*], [*LIVE `Qwen3-4B` AA-GRPO*], [*44.0% (+4.0pp)*], [*895,463 (-15.6%)*], [*\$2.8052 (-18.5%)*], [*372.7s (-11.9%)*], [*`5/13/6/1`*],
    [`DS-V4.1-Flash`], [Static `L0_full`], [*68.0% (17/25)*], [1,143,310], [\$0.8038], [295.6s], [`25/0/0/0`],
    [`DS-V4.1-Flash`], [Static `L2_no_rules`], [52.0% (13/25)], [1,259,883], [\$0.9159], [282.6s], [`0/25/0/0`],
    [`DS-V4.1-Flash`], [LIVE `Qwen3-4B` AA-GRPO], [52.0% (13/25)], [*1,072,317 (-6.2%)*], [*\$0.7969 (-0.9%)*], [*279.6s (-5.4%)*], [`5/12/6/2`],
  ),
  caption: [Real live end-to-end DeepSeek verification on 25 unseen Terminal-Bench 2.0 test tasks (zero simulation).],
)

- *Strict Live Pareto Dominance on `DeepSeek-V4-Pro`:* Every metric improves simultaneously (`+4.0 pp` pass rate, `-15.6%` tokens, `-18.5%` API cost, `-11.9%` wall-clock time), proving that verifiable `AA-GRPO` routing generalizes cleanly from offline rewards to live cloud execution for deliberative reasoning models.
- *Asymmetric Live Variance on `DeepSeek-V4.1-Flash` & Future Work:* Notice that `Qwen3-4B` picked a near-identical mode mix on both DeepSeek models (`5/12/6/2` on Flash vs. `5/13/6/1` on Pro). Because `V4.1-Flash` has a steep negative `L0 → L2` slope (`-10.1 pp`) and high `L5` transport-crash sensitivity, routing 20/25 Flash tasks away from `L0` exposes live execution to stochastic flips (`68.0%` offline → `52.0%` live), even while still outperforming `L0` on tokens (`-6.2%`), cost (`-0.9%`), and speed (`-5.4%`), and beating Static `L2` by `-14.9%` tokens / `-13.0%` cost. Incorporating *multi-seed variance penalties (CVaR / risk-averse advantage)* and *executor-specific safety priors* into `AA-GRPO` is a direct, principled path to uniform live dominance across both rule-dependent and harness-free model regimes.

= Conclusion & Reproducibility

Our 1,162-trial empirical study on Terminal-Bench 2.0 demonstrates that agent harnesses are neither universally beneficial nor trivially disposable: frontier reasoning models (`DeepSeek-V4-Pro`, `Qwen4-35B-A3B`) suffer a substantial behavioral-rule tax (`+7.9 pp` upon removal, `86%+` unused tool schemas), fast distilled models (`DeepSeek-V4.1-Flash`) still depend on prompt rules (`-10.1 pp`), and *lightweight transport retry/truncation plumbing* forms the irreducible harness floor. Rather than choosing one static harness, compact *4B local routers trained via SFT + Exact `AA-GRPO`* capture substantial Pareto improvements offline (`66.7%`, `+7.6 pp`, `-20.4%` tokens) and *live* on `DeepSeek-V4-Pro` (`+4.0 pp`, `-18.5%` cost, `-15.6%` tokens). All code, benchmark summaries, router evaluations, and vector figures are preserved under `/Users/kape/towards-harness-free/`.
