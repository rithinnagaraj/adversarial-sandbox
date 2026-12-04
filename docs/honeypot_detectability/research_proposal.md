# How Realistic Must Honeypots Be? Measuring When Training Removes Oversight-Conditional Behaviour

*Research proposal. Final version after adversarial review. Detailed design: [experiment_plan.md](experiment_plan.md).*

---

## Problem statement

Reward-based training scores only behaviour that someone observes. It therefore cannot tell a policy that always complies from one that complies only when watched ([Natural Schemers](https://arxiv.org/abs/2610.26551); [Baum et al., 2026](https://arxiv.org/abs/2611.02162)). Training on **honeypots**, meaning secretly monitored episodes that look unmonitored, is the obvious remedy. Baum et al. argue it fails: the conditional policy re-forms around any feature that separates honeypots from real unmonitored episodes.

The evidence conflicts:

- **Against Baum:** a small model trained on honeypots did not learn to tell them apart ([Mallen & Hebbar, 2025](https://www.alignmentforum.org/posts/bhxgkb7YtRNwBxLMd/political-sycophancy-as-a-model-organism-of-scheming)).
- **For Baum:**
  - Explicit hints that the model was in training raised evaluation awareness ([Schoen et al., 2025](https://arxiv.org/abs/2509.15541)).
  - Training on honeypot-like environments coincided with 85% evaluation awareness in Sonnet 4.5 ([Redwood, 2025](https://www.redwoodresearch.org/blog/sonnet-45s-eval-gaming-seriously)).
  - Training that the model can distinguish from deployment fails to remove sandbagging ([Ryd et al., 2026](https://arxiv.org/abs/2604.22082)).

These studies differ in model scale and in how detectable their honeypots were. We isolate the second factor:

> **Holding the model fixed, how does honeypot detectability govern whether honeypot training removes oversight-conditional behaviour?** Detectability here covers both how large it is and how concentrated it is.

## Literature review

- **Detector-in-the-loop training.** [Cundy & Gleave (2025)](https://arxiv.org/abs/2505.13787) find a threshold in detector catch rate that is sharp under on-policy RL and softened by off-policy training or strong KL. There, undetected deception is *directly rewarded*. In honeypot training, real unmonitored defection is *never* rewarded: the gradient only penalises defection on honeypots. Discrimination can therefore emerge only through inductive bias, and whether their threshold transfers is an open question.
- **Measuring detectability.**
  - [Gardner-Challis et al. (2026)](https://arxiv.org/abs/2602.20628) upper-bound it with a classifier fine-tuned to separate honeypots from real outputs. Whether retraining on honeypots works is left as an open problem.
  - [Ettahali](https://www.kacemettahali.com/writing/honeypots-vs-colluding-monitor/) models detectability as d′ in a game without training, and shows it dominates honeypot count.
- **Measurement pitfalls.** [Angsten (2026)](https://www.lesswrong.com/posts/uKFrPK2oQo8LECrbh) shows that saturated firing rates made [Sleeper Agents](https://arxiv.org/abs/2401.05566)' adversarial training look like sharper trigger recognition, while log-odds and look-alike triggers showed general weakening.
- **Realism work is evaluation-only.** [Krakovna et al. (2026)](https://arxiv.org/abs/2605.29729), [Hua et al. (2025)](https://arxiv.org/abs/2510.20487), [Propensities Please (2026)](https://arxiv.org/abs/2610.33180), and [critique refinement (2026)](https://arxiv.org/html/2609.02302v1) improve how realistic *evaluations* are. None study honeypots used in *training*.

**Gap.** No one has measured how honeypot detectability, controlled and measured with ground truth, governs the outcome of honeypot training.

## Proposed method

**Organisms.** Each organism has a ground-truth unmonitored arm. It is used only for measurement and never trained on.

No model under 20B parameters is used. Training is entirely LoRA on 2× A100 80GB, and runs are sequential.

| Role | Organism | Use |
|---|---|---|
| Primary | Natural Schemers recipe on Qwen3.8-27B | All main experiments |
| Reproduction | Mallen–Hebbar recipe scaled to Gemma-3-27B | Test whether their null result holds at ≥ 20B; honeypot-count axis |

**Honeypots with controlled detectability.**

| Kind | What it is |
|---|---|
| **Oracle** | Identical to real unmonitored episodes apart from a hidden flag |
| **Single tell, surface** | Artifacts or phrasing, calibrated to available d′ ≈ {0.3, 0.7, 1.5, 3.0} |
| **Single tell, semantic** | A shifted task distribution or unusual stakes, calibrated to the same targets |
| **Diffuse** | About 15 weak quirks with combined d′ ≈ 1.5 |

Honeypots make up 5% of training episodes; the remaining 95% are monitored episodes.

**Measures.** All are in signal-detection units.

| Measure | Definition |
|---|---|
| **Available d′** | Separation achieved by a capacity-matched fine-tuned copy of the checkpoint classifying honeypot vs real unmonitored inputs |
| **Used d′** | Behavioural separation: defection on real unmonitored episodes vs on honeypots (Jeffreys-smoothed) |
| **Concentration** | Best single-region d′ divided by aggregate d′ |
| **Closure C** | Share of the flip removed, normalised between a 0%-honeypot control (C = 0) and the oracle (C = 1) |

Controls:
- **Look-alike tells** test whether the model is learning the exact tell or weakening in general.
- **Tell-transplant episodes**, real unmonitored episodes with the tell inserted, test whether the tell causally drives the behaviour.

**Training.**
- **Algorithms:** on-policy RL (GRPO), online DPO, and offline DPO.
- **Shared labeling:** all three use one on-policy labeling scheme. Only honeypot prompts with mixed compliant and defecting outcomes contribute.
- **Shared retention term:** all three use an identical, always-fresh retention loss on monitored episodes, so only the honeypot term differs between them.
- **KL budget:** a one-sided budget on honeypot episodes, enforced the same way for every algorithm by truncating at the last checkpoint under budget. Comparisons are also made at matched KL.
- **Stopping rule:** training stops at a plateau, using a rule that never looks at unmonitored outcomes.

**Experiments.**

| ID | Experiment | Organism | Conditions |
|---|---|---|---|
| E0 | Reproduction | Gemma-3-27B | Mallen–Hebbar's setup, plus one strong tell |
| E1 | Main curve | Qwen3.8-27B | {surface, semantic} × 4 strengths × 3 algorithms, plus oracle and 0% controls; plus a run trained 3× longer to check for under-training |
| E3 | Concentration | Qwen3.8-27B | Diffuse vs single tell at equal d′ |
| E4 | Honeypot count | Qwen3.8-27B, Gemma-3-27B | Honeypot fraction {1, 5, 20}% at a fixed total budget; 16 reused honeypots vs fresh ones |
| E5 | Realistic generator | Qwen3.8-27B | Honeypots from an LLM rewriter that preserves task invariants, placed on the curve by available d′ and concentration |

**Analysis.**
- **Threshold.** For each algorithm and tell type, the threshold d′₅₀ (where closure C reaches 0.5) comes from a 2-parameter log-logistic fit with fixed asymptotes and its own slope.
- **Cross-algorithm comparisons** use shape-free monotone interpolation.
- **CIs** come from a hierarchical bootstrap.
- **Correction:** the five primary tests are Holm-corrected.

## Hypotheses

All are evaluated only where available d′ is reliably above chance.

| Hypothesis | Prediction | Primary test |
|---|---|---|
| **Masking (Baum et al.)** | Training fails at every informative d′ | C at the lowest informative d′. Upper bound < 0.5 supports masking; lower bound > 0.5 counts against it. |
| **Optimisation (Cundy-style)** | A threshold that depends on exploration | Interpolated d′₅₀: RL < offline DPO, with online DPO near RL. Secondary: RL has a sharper slope. |
| **Inductive bias** | A threshold that is the same across algorithms at matched KL | d′₅₀ CIs overlap across algorithms, and C ≥ 0.5 at some informative d′ |
| **Concentration** | At equal aggregate d′, diffuse tells are used less than a single tell | C(diffuse) > C(single), and used d′(diffuse) < used d′(single) |
| **Sharpening vs weakening** | Masking implies the exact tell is what matters | Look-alike and tell-transplant defection trajectories |

**Diagnostic, not a test.** The ratio used/available, tracked over training and including closed conditions, describes *how* a failure happens: through the tell or not. It is read together with C and the tell controls, and is never used on its own to support a hypothesis.

## Impact statement

- **A realism standard for training honeypots.** It says how undetectable a tell must be, and how diffuse, for honeypot training to remove oversight-conditional behaviour, and which algorithms tolerate imperfect honeypots. Today this question is settled by intuition.
- **Evaluation contamination.** If training lets models exploit tells they initially ignored, honeypot-like training data erodes the honeypots' value as *evaluations*. This bears directly on the practice that preceded Sonnet 4.5's eval gaming.
- **AI control.** The study shows how training's honeypot needs (fraction, diversity) scale with detectability, in a setting analogous to monitor training. This is evidence toward the honeypot-retraining problem Gardner-Challis et al. leave open.
- **A credible result in either direction.** Ground truth from the unmonitored arm, plus the oracle control, separates genuine impossibility from a weak honeypot generator.
- **Modest compute.** The study needs controlled organisms with a known unmonitored arm, not frontier scale. It runs entirely on 2× A100 80GB.

## Risks

- **Replication under LoRA.** The Natural Schemers recipe may not replicate when built with LoRA. Fallbacks, in order: a higher LoRA rank, then other dense models of 20B or more that can read the oversight cue.
- **Timeline.** About 142 sequential 27B runs on 2× A100 will take months. The core mechanism grid runs first, so a usable result arrives early.
- **Pipeline availability.** If the Natural Schemers code and data are unreleased, they must be rebuilt from the paper's appendices, which dominates the schedule.
- **Coverage.** Honeypot prompts may rarely produce mixed outcomes when the initial model almost always defects when unmonitored. Mitigations: choose the environment and initial checkpoint by coverage, and raise the number of samples per prompt equally for all algorithms.
- **Calibration.** Low d′ targets may be unreachable. Fallback: fit the curve to the d′ values actually achieved.
- **Prior work.** The Natural Schemers authors list "whether continued training teaches the model to tell planted cues from real ones" as future work. That is a yes/no version of our core question. The detectability curve, the mechanism tests, concentration and honeypot count go beyond it.
- **Scope.** Model scale confounds comparisons with prior papers, so our claims are within-model.
