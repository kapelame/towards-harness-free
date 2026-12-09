// 16:9 Widescreen Research Presentation — RL for Foundation Models (NYU CSCI-GA 3033)
#set page(
  width: 13.333in,
  height: 7.5in,
  margin: (x: 0.65in, top: 0.55in, bottom: 0.52in),
  fill: rgb("#ffffff"),
  footer: context {
    let p = counter(page).get().first()
    let n = counter(page).final().first()
    if p > 1 [
      #set text(size: 9pt, fill: rgb("#64748b"))
      #line(length: 100%, stroke: 0.5pt + rgb("#e2e8f0"))
      #v(0.25em)
      Towards Harness-Free: Verifiable RL Routing for Agent Harnesses · Xinkai Yuan (NYU CSCI-GA 3033)
      #h(1fr)
      #strong[#p / #n]
    ]
  },
)

#set text(font: ("Helvetica Neue", "Arial"), size: 14pt, fill: rgb("#0f172a"))
#set par(leading: 0.62em, spacing: 0.65em)

#let navy = rgb("#0f172a")
#let blue = rgb("#0072B2")
#let teal = rgb("#009E73")
#let orange = rgb("#D55E00")
#let slate = rgb("#475569")
#let lightbg = rgb("#f8fafc")

#let slide_header(tag, title) = {
  block(width: 100%)[
    #text(size: 10pt, weight: "bold", fill: blue, tracking: 0.8pt)[#upper(tag)]
    #v(-0.25em)
    #text(size: 24pt, weight: "bold", fill: navy)[#title]
    #v(-0.35em)
    #line(length: 100%, stroke: 1.8pt + blue)
  ]
  v(0.4em)
}

#let kpi(val, label, col: blue, bg: rgb("#f0f9ff")) = {
  box(
    width: 100%,
    inset: (x: 10pt, y: 8pt),
    radius: 6pt,
    fill: bg,
    stroke: (left: 3.5pt + col, rest: 0.6pt + rgb("#cbd5e1")),
  )[
    #text(size: 20pt, weight: "bold", fill: col)[#val] \
    #text(size: 10.5pt, fill: slate)[#label]
  ]
}

// ============================================================================
// SLIDE 1: TITLE SLIDE (0:00 - 0:20)
// ============================================================================
#v(0.8in)
#block(
  width: 100%,
  inset: (x: 24pt, y: 22pt),
  radius: 10pt,
  fill: rgb("#0f172a"),
)[
  #text(size: 12pt, weight: "bold", fill: rgb("#38bdf8"), tracking: 1.2pt)[
    NYU CSCI-GA 3033 · RL FOR FOUNDATION MODELS · FINAL PROJECT
  ]
  #v(0.45em)
  #text(size: 32pt, weight: "bold", fill: white)[
    Towards Harness-Free: Capability Boundaries & Verifiable RL Routing for Agent Harnesses
  ]
  #v(0.5em)
  #text(size: 15pt, fill: rgb("#cbd5e1"))[
    Disentangling Foundation Model Capability from Agent Scaffolding on Terminal-Bench 2.0 (89/89 Tasks)
  ]
]

#v(0.45in)
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 14pt,
  kpi("1,162 Runs", "Full 89/89 TB2 · 5 Models + 50 Live Cloud Trials", col: blue, bg: rgb("#f0f9ff")),
  kpi("18.0 pp Flip", "Opposite-Sign L0→L2 Crossover (Pro +7.9 vs Flash -10.1)", col: orange, bg: rgb("#fff7ed")),
  kpi("66.7% Pass", "Qwen3-4B Exact AA-GRPO (+7.6pp, -20.4% Tokens)", col: teal, bg: rgb("#ecfdf5")),
  kpi("Live Pareto", "Live DS-V4-Pro: +4.0pp · -15.6% Tok · -18.5% Cost", col: rgb("#065f46"), bg: rgb("#ecfdf5")),
)

#v(0.5in)
#align(center)[
  #text(size: 15pt, weight: "bold", fill: navy)[Xinkai Yuan (`xy2537@nyu.edu`)] \
  #text(size: 12pt, fill: slate)[Courant Institute of Mathematical Sciences, New York University · December 10, 2026] \
  #text(size: 11pt, fill: blue)[`github.com/kapelame/towards-harness-free`]
]

// ============================================================================
// SLIDE 2: MOTIVATION (0:20 - 1:00)
// ============================================================================
#pagebreak()
#slide_header("1. Motivation", "Do Frontier Coding Agents Still Need Heavy Harnesses?")

#grid(
  columns: (1.42fr, 1fr),
  gutter: 18pt,
  [
    #image("../paper_figures/full89_final/fig1_phase_transition.png", width: 100%)
    #v(-0.3em)
    #align(center)[#text(size: 10.5pt, fill: slate)[*Figure 1:* Full 89/89 Terminal-Bench 2.0 ablation across `dsh` harness levels (`L0 → L5`).]]
  ],
  [
    #block(inset: 12pt, radius: 7pt, fill: rgb("#fff7ed"), stroke: 1pt + rgb("#fdba74"))[
      #text(size: 13pt, weight: "bold", fill: orange)[18.0 pp Opposite-Sign Phase Transition]
      #v(0.2em)
      #set text(size: 11.8pt)
      Removing identical 3 KB prompt rules (`L0 → L2`):
      - *DeepSeek-V4-Pro:* *+7.9 pp* (`44.9% → 52.8%`, `-54s`, `+10 pp` on long-horizon tasks)
      - *DeepSeek-V4.1-Flash:* *-10.1 pp* (`61.8% → 51.7%`)
    ]
    #v(0.35em)
    #block(inset: 12pt, radius: 7pt, fill: lightbg, stroke: 1pt + rgb("#cbd5e1"))[
      #text(size: 13pt, weight: "bold", fill: navy)[Core Research Question]
      #v(0.2em)
      #set text(size: 11.8pt)
      - *No single static harness is globally optimal* across models—or even across tasks for the same model!
      - *Oracle dynamic routing* unlocks *+16.9 pp / -35% cost* on Pro and *+9.0 pp / -40% cost* on V4.1-Flash.
      - *Goal:* Train a compact local RL router (`<1s`) to select optimal harness complexity per `(task, executor)`.
    ]
  ]
)

// ============================================================================
// SLIDE 3: PRIOR WORK & POSITIONING (1:00 - 1:30)
// ============================================================================
#pagebreak()
#slide_header("2. Prior Work", "Bridging Agent Harnesses, LLM Routing, and Verifiable RL")

#set text(size: 12pt)
#table(
  columns: (1.1fr, 1.35fr, 1.45fr, 1.55fr),
  inset: 10pt,
  stroke: (x, y) => (
    top: if y == 0 { 1.5pt + navy } else { 0.5pt + rgb("#cbd5e1") },
    bottom: if y == 4 { 1.5pt + navy } else { 0.5pt + rgb("#cbd5e1") },
  ),
  fill: (_, y) => if y == 0 { rgb("#f1f5f9") } else if y == 4 { rgb("#ecfdf5") } else { white },
  table.header(
    [*Research Thread*], [*Representative Work*], [*Key Limitation*], [*Our Contribution*]
  ),
  [*Agent Harnesses & ACIs*],
  [ReAct (ICLR'23), SWE-agent (NeurIPS'24), OpenHands (2024)],
  [Evaluate monolithic model+harness black boxes; confound prompt, tools, & runtime.],
  [First *single-runtime (`dsh`)* progressive (`L0–L5`) & paired `LOO` ablation on full 89/89 TB2.],
  [*Learned LLM Routing*],
  [FrugalGPT (2023), RouteLLM (2024)],
  [Route single-turn queries across *models* (trade accuracy for cost).],
  [Route multi-step agents across *harness complexity* — improves *both* accuracy & efficiency.],
  [*Verifiable RL (RLVR)*],
  [GRPO / DeepSeekMath (2024), DeepSeek-R1 (2025)],
  [Monte-Carlo rollout variance & mode collapse over small discrete action spaces.],
  [*Exact All-Action GRPO (`AA-GRPO`)* over all $G=4$ counterfactuals (zero rollout variance).],
  [*Towards Harness-Free (Ours)*],
  [*HarnessRouter (`Qwen3-4B`)* + 1,162 TB2 Runs],
  [—],
  [*Offline + Live Pareto Dominance* + fast-crash reward-hacking diagnosis (`λ=0.50 → 0.15`).],
)

#v(0.5em)
#block(width: 100%, inset: 12pt, radius: 7pt, fill: rgb("#f0f9ff"), stroke: (left: 4pt + blue))[
  #text(size: 12.5pt, fill: navy)[
    *Mechanistic Insight Missing from Prior Work:* Frontier models invoke only *11–14%* of 22 exposed tools (`80–86%` raw `bash`) and collapse at `L5` from *unretried transport drops (`1% → 38%`)*—isolating lightweight retry plumbing, not prompt rules, as the irreducible harness floor.
  ]
]

// ============================================================================
// SLIDE 4: METHOD — ARCHITECTURE & EXACT AA-GRPO (1:30 - 2:20)
// ============================================================================
#pagebreak()
#slide_header("3. Method", "HarnessRouter: LoRA SFT + Exact All-Action Verifiable GRPO")

#align(center)[
  #image("../paper_figures/full89_final/fig0_architecture_pipeline.png", width: 76%)
]
#v(0.15em)
#grid(
  columns: (1.28fr, 1fr),
  gutter: 14pt,
  block(inset: 9pt, radius: 7pt, fill: rgb("#fff7ed"), stroke: 1pt + rgb("#fdba74"))[
    #text(size: 11.5pt, weight: "bold", fill: orange)[Exact All-Action Verifiable GRPO (`AA-GRPO`)] \
    #set text(size: 10pt)
    Because $|cal(A)| = 4$ with exact verified counterfactual rewards $R(x, a)$:
    $ A(x,a) = (R(x,a) - mu_R (x)) / (sigma_R (x) + epsilon), quad cal(L)_"AA-GRPO" = -EE_x [ sum_(a in cal(A)) "sg"((pi_theta (a|x))/(pi_"ref" (a|x))) "clip"(rho_a) A(x,a) - beta D_"KL" + alpha cal(H) ] $
    Zero rollout variance · Breaks LoRA SFT majority-class collapse (`62/66 L2`).
  ],
  block(inset: 9pt, radius: 7pt, fill: rgb("#fef2f2"), stroke: 1pt + rgb("#fca5a5"))[
    #text(size: 11.5pt, weight: "bold", fill: rgb("#b91c1c"))[RL Reward-Hacking Discovery (`λ=0.50 → 0.15`)] \
    #set text(size: 10pt)
    $ R(x,a) = bb(1)["pass"] - lambda_c tilde(c) - lambda_t tilde(t) - lambda_tau tilde(tau) $
    - *Cost-First (`λ=0.50`):* `0`-token `L5` crashes ($R approx 0$) outscore slow passing `L2` → `Qwen3-4B` collapses to `63/66 L5` (`50.0%`).
    - *Accuracy-First (`λ=0.15`):* Pass strictly dominates Fail → *+16.7 pp* pass jump (`66.7%`)!
  ]
)

// ============================================================================
// SLIDE 5: EXPERIMENTS I — MECHANISTIC TAX & LOO ATTRIBUTION (2:20 - 2:55)
// ============================================================================
#pagebreak()
#slide_header("4. Experiments (I)", "Mechanistic Evidence: Schema Tax, Retry Floor & Causal LOO")

#grid(
  columns: (1.05fr, 1fr),
  gutter: 14pt,
  [
    #image("../paper_figures/full89_final/fig3_mechanistic_tax.png", width: 100%)
    #v(-0.2em)
    #text(size: 10.5pt, fill: slate)[*Left:* 86–89% of 22 tools go unused at `L0_full`; `L4` triggers monotonic emergent shell self-scaffolding (`1.93×` on `Qwen3-Coder-30B`). *Right:* `L5` fails from unretried transport drops (`1% → 38%`).]
  ],
  [
    #image("../paper_figures/full89_final/fig2_loo_attribution.png", width: 100%)
    #v(-0.2em)
    #text(size: 10.5pt, fill: slate)[*Paired Core-20 LOO:* Removing *any* layer boosts `V4-Pro` (`+5` to `+10 pp`, `-44%` tok). On `V4-Flash`, stripping rules while keeping orchestration tools drops `-15 pp` (`+60%` tok), whereas `Joint L2` hits `100%`!]
  ]
)
#v(0.35em)
#block(width: 100%, inset: (x: 12pt, y: 8pt), radius: 6pt, fill: lightbg, stroke: 0.8pt + rgb("#cbd5e1"))[
  #set text(size: 11pt)
  *Zero-Leakage Evaluation Protocol:* All 89 Terminal-Bench 2.0 tasks strictly split by task ID into *54 Train (124 pairs) / 10 Disjoint Valid (28 pairs) / 25 Unseen Test (66 pairs across 4 executors)*. All cloud runs executed during DeepSeek off-peak hours on NYU HPC.
]

// ============================================================================
// SLIDE 6: EXPERIMENTS II — PARETO FRONTIER & 5-SCALE ROUTING LAW (2:55 - 3:30)
// ============================================================================
#pagebreak()
#slide_header("4. Experiments (II)", "Held-Out Pareto Dominance & 0.5B → 7B Scaling Law (N = 66)")

#grid(
  columns: (1.28fr, 1fr),
  gutter: 16pt,
  [
    #image("../paper_figures/full89_final/fig4_router_pareto.png", width: 100%)
  ],
  [
    #text(size: 12.5pt, weight: "bold", fill: navy)[Champion: `Qwen3-4B` SFT + Exact `AA-GRPO`]
    #v(0.15em)
    #set text(size: 10.2pt)
    #table(
      columns: (1.55fr, 0.72fr, 0.82fr, 0.72fr),
      inset: 5.5pt,
      stroke: (x, y) => (top: if y == 0 { 1.2pt + navy } else { 0.4pt + rgb("#cbd5e1") }, bottom: if y == 8 { 1.2pt + navy } else { 0pt }),
      fill: (_, y) => if y == 6 { rgb("#fff7ed") } else if y == 0 { rgb("#f1f5f9") } else { white },
      table.header([*Policy (`N=66`)*], [*Pass*], [*Avg Tok*], [*Cost*]),
      [Static `L0_full`], [59.1%], [941K], [\$4.35],
      [Best Static (`L4`)], [60.6%], [863K], [\$4.44],
      [`Qwen2.5-0.5B` RL], [53.0%], [849K], [\$4.34],
      [`Qwen3-1.7B` RL], [57.6%], [960K], [\$4.28],
      [`Qwen3-4B` LoRA SFT], [59.1%], [1,011K], [\$4.38],
      [*`Qwen3-4B` AA-GRPO*], [*66.7%*], [*749K*], [*\$3.84*],
      [`Qwen2.5-7B` AA-GRPO], [66.7%], [905K], [\$3.95],
      [_Oracle Upper Bound_], [_77.3%_], [_528K_], [_\$2.48_],
    )
    #v(0.25em)
    #block(inset: 9pt, radius: 6pt, fill: rgb("#ecfdf5"), stroke: (left: 3.5pt + teal))[
      #set text(size: 10.6pt)
      - *Strict Pareto Dominance:* `+7.6 pp` vs `L0`/SFT, `-20.4%` tokens, `-11.7%` cost, `-16.7%` latency.
      - *Balanced Non-Collapsed Mix:* `L0:11 / L2:34 / L4:16 / L5:5` (`37.9%` Oracle match).
      - *Sharp 4B Scaling Threshold:* Outperforms even `7B` on tokens (`-17%`) and reward (`0.5236`).
    ]
  ]
)

// ============================================================================
// SLIDE 7: EXPERIMENTS III — LIVE DEEPSEEK VERIFICATION & TAKEAWAY (3:30 - 4:00)
// ============================================================================
#pagebreak()
#slide_header("4. Experiments (III) & Conclusion", "Real Live End-to-End DeepSeek Verification (Zero Simulation)")

#align(center)[
  #image("../paper_figures/full89_final/fig5_router_scaling_and_live.png", width: 73%)
]
#v(0.15em)
#grid(
  columns: (1.1fr, 1fr),
  gutter: 14pt,
  block(inset: 9pt, radius: 7pt, fill: rgb("#ecfdf5"), stroke: 1.2pt + teal)[
    #text(size: 11.5pt, weight: "bold", fill: rgb("#065f46"))[Live `DeepSeek-V4-Pro` (25 Unseen Tasks): Strict Dominance]
    #set text(size: 10.4pt)
    - *Pass Rate:* `40.0% → 44.0%` (*+4.0 pp*)
    - *Tokens:* `1,061K → 895K` (*-15.6%*) · *Cost:* `$3.44 → $2.81` (*-18.5%*)
    - *Wall-Clock Time:* `423.1s → 372.7s` (*-11.9%*) · Picks: `5/13/6/1`
  ],
  block(inset: 9pt, radius: 7pt, fill: rgb("#f8fafc"), stroke: 1.2pt + rgb("#94a3b8"))[
    #text(size: 11.5pt, weight: "bold", fill: navy)[Honest Limitation (`V4.1-Flash`) & Next Steps]
    #set text(size: 10.4pt)
    - Live `V4.1-Flash` cuts tokens (`-6.2%`), cost (`-0.9%`), latency (`-5.4%`), but drops offline `68% → 52%` live (`20/25` routed off `L0`).
    - *Next:* Risk-averse *CVaR `AA-GRPO`* + executor safety priors.
    - *Code & Paper:* `github.com/kapelame/towards-harness-free`
  ]
)
