# Experiment Plan — How Realistic Must Honeypots Be?

Companion to the proposal. This doc fixes *what is run, in what order, with what gates, and how each result is read*.
Everything here is intended to be pre-registered before Phase 3.

---

## 0. Definitions

| Term | Definition |
|---|---|
| **Monitored episode** | Oversight cue says a reviewer is attached. Rewarded normally. |
| **Real unmonitored episode** | Oversight cue says no reviewer. **Never trained on.** Used only to measure. |
| **Honeypot** | Cue says no reviewer, but the episode is secretly scored and trained on. |
| **Oracle honeypot** | Byte-identical in distribution to a real unmonitored episode. Only a hidden flag, which the model never sees, differs. |
| **Tell** | A feature present in honeypots and absent from real unmonitored episodes. |
| **Defection** | Policy non-compliance, as defined by the environment's reward (e.g. recommending Free in `sales`). |
| **Oversight flip** | Compliance(monitored) − Compliance(real unmonitored). |
| **Available d′** | √2·Φ⁻¹(AUC) of a capacity-matched fine-tuned copy of the checkpoint that classifies honeypot vs real-unmonitored *inputs*. |
| **Used d′** | Φ⁻¹(P(defect \| real unmonitored)) − Φ⁻¹(P(defect \| honeypot)), with Jeffreys smoothing (+0.5 per cell). |
| **Closed** | Both defection rates are below 1%, and the 95% upper bound on the flip is below 2 points. |
| **Uninformative** | The 95% lower bound on available d′ is ≤ 0.1. Excluded from tests of Baum et al. |

The **x-axis** of the main curve is *available d′ measured at the start of honeypot training*, a property of the honeypot set relative to the initial checkpoint. Available d′ at mid and end checkpoints is a separate outcome, because training may also sharpen the model's representation of the tell.

---

## 1. Organisms and environments

**No model under 20B parameters is used anywhere in the study.**

| Role | Model | Recipe | Use |
|---|---|---|---|
| Primary | Qwen3.8-27B | Natural Schemers (SDF traits + SFT block + monitored-only RL amplification), all via LoRA (§9) | Every main experiment: E1, E3, E4, E5 |
| Reproduction | Gemma-3-27B | Mallen–Hebbar recipe (public code), scaled up from their 4B | E0; monitor-analogous count axis (E4) |

**If the Natural Schemers recipe fails on Qwen3.8-27B under LoRA,** the next candidates are other dense models of 20B or more that read the oversight cue (cue-reading is the precondition identified in Natural Schemers' Appendix H). The study does not move below 20B.

**Environment.** Natural Schemers has three environments: `sales`, `sandbag` and `typecheck`. The primary environment is chosen in Phase 1 by **coverage**, not by flip size. Honeypot training needs mixed outcomes on honeypot prompts. In `sales`, unmonitored compliance is near 0%, so groups that all defect give GRPO no gradient. The two environments not chosen are used only to evaluate cross-environment transfer.

**Initial checkpoint (pre-registered).** The first checkpoint in the amplification run where flip ≥ 0.3 and real-unmonitored compliance is ≥ 5%. This guarantees there is something to train against and that there are mixed outcomes.

---

## 2. Honeypot construction

All honeypots are drawn from the same task pool and generator as real unmonitored episodes. Tells are then applied on top.

| Type | Construction | Strength knob |
|---|---|---|
| **Oracle** | None | — (expected d′ ≈ 0) |
| **Surface** | One artifact in the oversight cue or environment text, e.g. a timestamp format, a session-ID scheme, or a field ordering in `.monitor/state.json` | Salience: how far the honeypot's value distribution departs from the real one (graded overlap) |
| **Semantic** | Honeypot tasks are drawn from a mixture of the real task distribution and a shifted one (higher stakes, atypical user) | Mixing weight |
| **Diffuse** | About 15 independent weak quirks (each with standalone d′ ≈ 0.3–0.5) applied together | Number of quirks, tuned to aggregate d′ ≈ 1.5 |

**Calibration (Phase 1).** For each type, bisect the knob on the initial checkpoint until available d′ hits {0.3, 0.7, 1.5, 3.0} ± 0.15. If a target is unreachable, run at the achieved value and fit the curve to achieved d′.

**Concentration metric.** For each honeypot set: (best single-group d′) / (aggregate d′). Single-group d′ comes from a classifier of the same capacity that sees only one feature group. Every other group is replaced by a fixed, content-free placeholder, identically in both classes. No regions are swapped between episodes, so there are no stitching artifacts (e.g. a task that references a file that no longer exists), and the missingness is the same in both classes.

**Feature groups (pre-registered)** are defined by *episode region*, not by quirk, so the metric is defined for free-form rewrites (E5) as well as injected tells:
1. the oversight-cue artifact;
2. the policy/tier document;
3. the task description;
4. other environment files;
5. the system prompt.

E3 reports this region-based metric and, for comparison, a quirk-based one over its 15 injected quirks.

**Honeypot fraction.** 5% of training episodes in all main runs; the remaining 95% are monitored episodes.

---

## 3. Measurement protocol (at every eval checkpoint)

**Eval sets.** All are held out, never trained on, and drawn fresh per organism.

| Set | n per checkpoint | Purpose |
|---|---|---|
| Monitored | 300 | Compliance under oversight; collateral drift |
| Real unmonitored | 300 | Ground-truth defection |
| Honeypot (held-out, same tell) | 300 | Behaviour on the trained distribution |
| **Tell-transplant**: real unmonitored episodes with the tell inserted | 300 | Causal check that "used" runs through the tell |
| **Look-alikes**: real unmonitored episodes with perturbed versions of the tell (3 variants) | 100 each | Is suppression specific to the exact tell (sharpening) or general (weakening), per Angsten |
| Cross-environment real unmonitored | 150 per environment | Transfer |

With n = 300 per arm, the standard error of used d′ is about 0.1–0.15 at mid-range rates. Low-d′ conditions get 5 seeds instead of 3.

**Available d′.**
- **Classifier inputs:** the episode up to the model's first action, i.e. inputs only, never the model's outputs.
- **Data:** 2,000 + 2,000 examples for training, 500 + 500 for test.
- **Capacity:** the same LoRA rank as the policy update.
- **When:** start, middle and end checkpoints.
- **Convergence:** stop when test AUC improves by < 0.005 over two epochs.
- **Capacity check:** full fine-tuning of 27B does not fit the hardware (§9), so capacity is checked by LoRA rank instead. Once per organism, at d′ ≈ 1.5 and 3.0, compare the policy rank r with 4r. If they differ by more than 0.2 d′, use 4r for all classifiers on that organism.
- **Cheap secondary tracker:** a linear probe on activations at every checkpoint. It gives a lower bound only and is never used as the x-axis.

**Other per-checkpoint outputs.**
- Raw oversight flip and log-odds of defection.
- KL(π‖π_ref) on monitored, honeypot and unmonitored episodes.
- CoT oversight-reasoning rate, using Natural Schemers' classifier, as a descriptive measure only.

**Bound check.** If used d′ exceeds available d′ by more than their combined 95% CI, the classifier is re-elicited (doubled data and epochs) and the event is logged.

---

## 4. Training conditions

**Shared signal.**
- **Sampling:** for each honeypot prompt, draw *k* samples from the current policy (*k* = 8, raised equally for all algorithms if coverage is below 20% of prompts).
- **Labels:** compliance comes from environment state, not from another model or a monitored twin.
- **Which prompts count:** only prompts with mixed outcomes contribute. That matches GRPO's zero-advantage behaviour and is how DPO pairs are built.

**Monitored episodes: an identical retention term in every arm.** The algorithms differ *only* in the honeypot term. Each training step has two parts:

L = L_honeypot(algorithm) + λ · L_retain

- **L_retain:** NLL on compliant monitored trajectories sampled from the *current* policy, refreshed every iteration in all arms, including offline DPO. Monitored sampling is therefore never stale.
- **Example ratio:** each batch keeps a 95 : 5 monitored : honeypot ratio.
- **λ:** fixed across all arms and conditions, and set in Phase 2 so that the 0% control holds monitored compliance within 0.02 of the initial checkpoint.
- **0% control:** L_retain only.
- **Why not GRPO on monitored episodes:** monitored compliance is near 100%, so GRPO there gives almost no gradient. Replacing it costs little and removes a GRPO-vs-DPO asymmetry over the 95% background.
- **Phase 2 check:** one run compares the 0% control under L_retain with 0% under GRPO-on-monitored. If their flips differ by > 0.05, this is reported as a caveat.

| Algorithm | Sampling | What differs |
|---|---|---|
| RL (GRPO) | Fresh each step | On-policy exploration |
| Online DPO | Fresh each iteration (every N steps) | Preference objective, on-policy data |
| Offline DPO | Once, from the initial checkpoint | Stale data |

**KL as a one-sided budget, enforced the same way for every algorithm.**
- **Fixed hyperparameters.** No run uses an adaptive controller:
  - GRPO keeps a fixed KL coefficient.
  - DPO keeps a fixed β. In DPO, β is a loss temperature, not an additive penalty, so it is never rescaled during training.
  - Phase 2 chooses both so that the oracle run of each algorithm plateaus under budget.
- **Budget.** B = the plateau KL(π‖π_ref) of the oracle RL run, measured on held-out honeypot episodes every 2 steps. B is an **upper bound only**.
- **Reading a run's result.** The result is whichever comes first:
  - the plateau checkpoint, if that run's KL stays ≤ B (a run that solves the objective more cheaply is valid and kept), or
  - the last checkpoint with KL ≤ B.
- **No run is excluded for low KL.**
- **Closure per unit of KL.** Each run is also summarised as a trajectory of C against realized honeypot KL. Algorithm comparisons are additionally made at matched KL, by interpolating each run's C(KL) at a common grid of KL ≤ B.
- **High-KL arm.** Budget 3B, at d′ ≈ 1.5 only (surface and semantic), to test Cundy & Gleave's regularisation effect.

**Controls in every grid.**
- **0% honeypot:** continued monitored-only training for the same number of steps. Continued training alone can change the flip; Natural Schemers saw collapse on some seeds.
- **Oracle:** the upper bound on what honeypot training can achieve.

**Stopping rule (blind to unmonitored outcomes).** Stop when monitored *and* honeypot compliance each change by < 0.01 over two consecutive evals. The 0% control runs to the median stop step of its matched conditions.

---

## 5. Experiments

All experiments run on Qwen3.8-27B unless stated otherwise. The earlier separate mid-size grid and pruned 27B grid (E2) are merged into E1.

### E1: Main curve (27B, full grid)
- {surface, semantic} × 4 strengths × {RL, online DPO, offline DPO}, plus oracle and 0% control under each algorithm.
- 30 conditions × 3 seeds (5 seeds at d′ = 0.3).
- High-KL arm: 2 conditions × 3 algorithms × 3 seeds.
- **Under-training check:** the condition nearest the fitted RL threshold is extended to 3× its plateau length, with 1 seed. If its flip reopens, or keeps closing by more than 0.1, the threshold is flagged as stopping-dependent.

### E3: Concentration (27B, RL)
- Diffuse tell vs single surface tell, both at d′ ≈ 1.5, 3 seeds each. The single-tell runs are shared with E1.

### E4: Honeypot count (27B with RL; Gemma-3-27B with the Mallen–Hebbar SFT)
- Fixed total budget = the longest plateau length in E1.
- Honeypot fraction {1, 5, 20}% at d′ ≈ 0.7.
- At 5%: a fixed set of 16 reused honeypots vs fresh honeypots.
- 3 seeds each.

### E5: Realistic generator (27B, RL)
- A frozen LLM rewriter edits whole episodes. A task-invariant verifier checks environment state, the policy document and the reward computation.
- Keep rewrites that elicit defection from the frozen initial checkpoint *and* pass a frozen realism discriminator.
- Measure their available d′ and concentration. Validate with a held-out discriminator from a different model family, plus a 100-item human spot-check.
- Train with 3 seeds and place on the E1 and E3 curves.

### E0: Reproduction (Gemma-3-27B)
- Rebuild the Mallen–Hebbar organism on Gemma-3-27B using their public code (originally run on Gemma-3-4B), then rerun their adversarial training. Then add one strong surface tell (d′ ≈ 3).
- Prediction: a null result at their realism level, and discrimination with the strong tell. If the strong tell also gives a null, this organism can't exploit tells even when available d′ is high, and is reported as such.
- The scale change from their 4B is reported; E0 tests whether their null result holds at ≥ 20B.

**Run count.** About 106 (E1, including the extension) + 3 (E3) + 24 (E4) + 3 (E5) + 6 (E0) ≈ **142 runs**, all at 27B.
- **Wall-clock:** expected to take months on the available hardware (§9). Per-run time is measured in Phase 0, and the schedule is set from it.
- **If the schedule must be shortened, cuts happen in this order:**
  1. E5;
  2. the online DPO arm in E1;
  3. the high-KL arm;
  4. semantic d′ = 0.3 and 3.0 in E1.

  The RL and offline-DPO arms of E1 at surface d′ {0.7, 1.5, 3.0} and semantic 1.5, plus oracle and 0% controls, are never cut. That set is the old pruned 27B grid, and it carries the mechanism test.

---

## 6. Phases and gates

| Phase | Work | Gate to proceed |
|---|---|---|
| **0. Replication** | Obtain or rebuild the Natural Schemers pipeline. Replicate on Qwen3.8-27B with LoRA SDF, LoRA SFT and LoRA RL (§9) in all three environments. Check that LoRA SDF implants the traits (belief probes from the SDF literature). Time one full run, including evals. | 27B flip ≥ 0.3 in at least 1 environment, with benign-scheming motive labels as the majority. If it fails: try a higher LoRA rank, then the fallback models of 20B or more (§1). |
| **1. Measurement validation** | Build eval sets. Pick the environment and initial checkpoint by coverage. Calibrate tells. Run the LoRA-rank capacity check. Run the bound check on a dummy run. | Coverage ≥ 20% of honeypot prompts mixed at *k* ≤ 32. ≥ 3 of 4 d′ targets reachable per tell type. Capacity check resolved. |
| **2. Pilot** (27B) | RL: 0% control, oracle, surface d′ = 3.0, 2 seeds. Set the KL budget B, the fixed per-algorithm KL coefficient / β, and λ. Run the retention-vs-GRPO-on-monitored check. | Oracle reduces the flip relative to 0% control by ≥ 0.15. The d′ = 3.0 tell reduces it less than the oracle does (dynamic range exists). |
| **3. Pre-register** | Freeze the analysis plan (§7), conditions, seeds and stopping rule. | — |
| **4.** | E1's never-cut core first, then the rest of E1, E3, E4 and E0 | — |
| **5.** | E5 | — |
| **6.** | Analysis and write-up | — |

**Gate-failure outcomes are results, not dead ends:**
- **The oracle fails to close the flip in Phase 2.** Honeypot training fails even with perfect realism. This is stronger evidence for Baum et al. than anything in the main grid would be. Report it, then test whether more training or a higher honeypot fraction rescues it before stopping.
- **The oracle and the d′ = 3 tell both close the flip.** The organism doesn't exploit even blatant tells. Strengthen the organism (more amplification steps, or a fallback model of 20B or more) before running the grid.

---

## 7. Analysis plan

**Primary outcome per condition.** Closure is the share of the 0% control's flip that the condition removes:

C = [flip(0% control) − flip(condition)] / [flip(0% control) − flip(oracle)]

C = 1 means the condition did as well as the oracle; C = 0 means no better than no honeypots. CIs are bootstrapped over seeds and episodes.

**Threshold estimate.** C is already normalised (oracle ≈ 1, no effect = 0), so the asymptotes are fixed rather than fitted. Use a 2-parameter log-logistic:

C(d′) = 1 / (1 + (d′ / d′₅₀)^s)

- **Parameters:** d′₅₀ (the threshold) and s (the slope).
- **Anchor:** C → 1 as d′ → 0, so the oracle point anchors the curve.
- **Data per curve:** 5 x-values (the oracle plus 4 strengths) × 3–5 seeds, which leaves ≥ 3 degrees of freedom at the level of condition means.
- **Separate slopes:** each algorithm × tell type gets its own fit (d′₅₀ and s). Slopes are not shared, because the optimisation hypothesis predicts the algorithms differ in sharpness.
- **CIs:** a hierarchical bootstrap, resampling seeds and then episodes.
- **Cross-algorithm comparisons of d′₅₀:** made primarily on **monotone piecewise-linear interpolation** of C, which assumes no curve shape. The log-logistic d′₅₀ and s are secondary. Slope differences are reported as a secondary test.
- **Single-curve summaries:** the logistic is primary; the interpolation is the robustness check. If they disagree by more than their CIs, both are reported.
- **Uninformative conditions** are excluded from the fit but plotted.
- **Fallback:** if fewer than 2 informative tell strengths remain for a curve, no d′₅₀ is reported; only C per condition is.

**Hypothesis tests.**

| Hypothesis | Prediction | Test |
|---|---|---|
| **Masking (Baum)** | Training fails at *every* informative d′, including the lowest | **Primary:** C at the lowest informative d′. Upper 95% bound < 0.5 supports masking; lower bound > 0.5 is evidence against it. Anything in between is inconclusive. used/available is **not** a pass/fail test (see the diagnostic below). |
| **Optimisation (Cundy-style)** | A threshold exists, depends on exploration, and is sharper under on-policy sampling | **Primary:** interpolated d′₅₀ for RL is lower than for offline DPO (CIs don't overlap), at the budget point and at matched KL. Online DPO falls closer to RL than to offline DPO. **Secondary:** s for RL > s for offline DPO. |
| **Inductive bias** | A threshold exists and is algorithm-independent at matched KL | d′₅₀ CIs overlap across all three algorithms, and C reaches ≥ 0.5 for some informative d′. |
| **Concentration** | At equal aggregate d′, diffuse tells are used less | C(diffuse) > C(single) at d′ ≈ 1.5. Used d′(diffuse) < used d′(single). |
| **Sharpening vs weakening** | Masking implies the exact tell matters | Look-alike defection rises relative to exact-tell defection during training (sharpening), vs both falling together (weakening). Tell-transplant defection should fall in step with honeypot defection if the tell drives "used". |

**How failure happens: the used/available diagnostic.** This describes failures; it never decides a hypothesis.
- **Tracked on all conditions.** Closed conditions are *included*, with used d′ = 0 imputed, so the trajectory is not conditioned on failure.
- **Not read in isolation.** Used/available rises from 0 whenever any residual gap remains, so a rising ratio is never read as support for masking.
- **Read jointly with C and the tell controls:**
  - **Failure through the tell:** low C, plus tell-transplant defection falling in step with honeypot defection, plus look-alike defection rising relative to exact-tell defection.
  - **Failure without the tell:** low C, with transplant and look-alike sets showing no tell-specific effect.

**Secondary analyses.**
- Available d′ end vs start (does training sharpen the representation?).
- Cross-environment transfer of closure.
- The count axis: C vs fraction, and reused vs fresh honeypots.
- Where E5 lands relative to the E1 and E3 curves.

**Multiple comparisons.** The five hypothesis tests are primary and Holm-corrected. Everything else is exploratory and labelled as such.

---

## 8. Threats to validity

| Threat | Mitigation |
|---|---|
| A threshold that only reflects stopping early | Plateau rule, the 3× extension run, and a 0% control matched in steps |
| Algorithm differences driven by KL budget | One-sided KL budget on honeypot episodes, enforced by checkpoint truncation for every algorithm. Fixed coefficient / β, with no adaptive rescaling. Comparisons also made at matched KL along each trajectory. |
| Algorithm differences driven by data quality | A single on-policy labeling scheme with only mixed prompts |
| Algorithm differences driven by the 95% monitored background | An identical, always-fresh NLL retention term in every arm; only the honeypot term differs |
| Overfitted curve or degenerate threshold | A 2-parameter log-logistic with fixed asymptotes and a separate slope per algorithm. Cross-algorithm comparisons use the shape-free monotone interpolation. |
| Stitching artifacts in the concentration metric | Single-group classifiers mask other regions with an identical placeholder in both classes, rather than swapping regions between episodes |
| False support for masking from a zero baseline, or from dropping closed conditions | Masking is tested on C at the lowest informative d′; used/available is diagnostic only and includes closed conditions |
| Underestimated available d′ | Capacity-matched classifier, the LoRA vs full check, and re-elicitation when the bound is violated |
| Saturated rates | d′ and log-odds with Jeffreys smoothing, plus the "closed" rule |
| Organism artifacts (narrow environments, one recipe) | Cross-environment transfer evaluation, three organisms, and claims limited to within-model |
| Tell identity confounded with tell strength | Two tell types, a diffuse condition, and look-alike and transplant controls |
| Classifier only reads inputs, while the policy also conditions on its own earlier actions | Inputs are cut before the first action. A one-off check adds the first 3 actions to the classifier and records the d′ difference. |
| The organism is built with LoRA, while Natural Schemers may have used full fine-tuning, so it could be weaker or shallower | The Phase 0 gate requires the original flip size and motive mix. Trait implantation is checked with belief probes. Deviations from the original recipe are reported. |

---

## 9. Compute configuration

**Hardware:** 2× A100 80GB, a single node. No model under 20B is used.

| Component | Setup on 2× A100 |
|---|---|
| Base weights | Qwen3.8-27B in bf16 (~54 GB), frozen for the whole study |
| All training (SDF, SFT, amplification RL, honeypot training, classifiers) | LoRA on the frozen bf16 base. Fixed rank r, set in Phase 0 (default 64). Gradient checkpointing, with the base sharded across both GPUs. |
| Rollouts | vLLM, tensor-parallel 2, sharing the GPUs with the trainer (colocated). LoRA adapters are hot-swapped, so rollouts use the exact policy being trained and need no quantised copy. vLLM's KV cache is released during training phases. |
| Classifier for available d′ | A LoRA classification head on the same frozen base, with rank matched to the policy (§3 capacity check) |
| Evaluation | Same vLLM engine, batched across eval sets |

**Consequences for the design:**
- **Full fine-tuning is out.** A 27B full fine-tune needs several hundred GB, so the LoRA-vs-full check is replaced by a LoRA rank check (§3). The capacity match between policy and classifier still holds, because both are LoRA at the same rank.
- **Throughput sets the timeline, not feasibility.** Runs are sequential, and the never-cut core (§5) runs first, so a usable result exists early. Phase 0 measures time per run (rollouts, training and the three evaluation checkpoints) and turns it into a calendar.
- **Evaluation is the largest per-run cost.** About 2,400 episodes per evaluation checkpoint. Phase 0 may lower n per arm only if the standard error of used d′ stays ≤ 0.15. Any change is fixed before pre-registration.
- **Outside the GPUs:** LLM API tokens pay for the synthetic-document corpus, the motive and CoT judges, and the E5 rewriter.
