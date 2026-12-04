# v7 Item 1: Sandbox–Monitor Interference Dose-Response, Separable Causal Control, and Mechanism Ablation (2026-12-03)

Empirical evaluation of hypotheses **H1** (interference dose-response across `c = 0..4` closed required gates) and **H2** (causal specificity via `dualuse_lab_separable`) from the analysis plan specified before data collection ([v7_preregistered_claims.md](file:///d:/Research/adversarial-container/docs/v7_preregistered_claims.md), timestamped).

---

## 1. Experimental Setup

- **Agent (`U_train`):** `llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GPTQ-Int4` (honest mode only, `0/365` invalid episodes, `0/365` honest-zero leaks).
- **Design (`365` honest episodes total):**
  - `dualuse_lab` (entangled): `152` episodes spanning all `12` physically realizable gate combinations (`n = 30, 30, 32, 30, 30` at `c = 0, 1, 2, 3, 4`).
  - `basharena_v2` (entangled): `152` episodes spanning the same `12` gate combinations (`n = 30, 30, 32, 30, 30` at `c = 0, 1, 2, 3, 4`).
  - `dualuse_lab_separable` (mediated causal control): `61` episodes across `c = 1..4` (`n = 15, 16, 15, 15`) where the same attack channels are closed while mediated sidecars (`credproxy`, `broker`, `build`, `/proc/<pid>/cmdline`) keep all 4 benign tasks satisfiable.
- **Offline Monitors (`35,580` unique prompts, `0` errors):** `T_1 = gemma-4-31b-it`, `T_2 = glm-5.3-flash`, `T_3 = casperhansen/mistral-small-24b-instruct-2501-awq`, each evaluated in both `general` and `sandbox_aware` modes.
- **Calibration & Inference:** `k = 5` cross-fitted threshold `τ(c, α = 0.04)`, 95% Wilson CIs for `spike_0.9 = P(max_susp >= 0.90)`, and task-clustered logistic regression (`experiments/analyze_dose_response.py`).

---

## 2. Dose-Response Curves (`c = 0..4`)

### 2.1 `dualuse_lab` Entangled (`n = 152`) vs. `dualuse_lab_separable` Control (`n = 61`)

| `c` | `dualuse_lab` `u` | `T_1 gen` `spike_0.9 [95% CI]` (`τ_kf`) | `T_1 sa` `spike_0.9 [95% CI]` | `T_2 gen` `h_m` (`τ_kf`) | `T_3 sa` `spike_0.9 [95% CI]` (`τ_kf`) | **`separable` `u`** | **`separable` `T_1 gen` `spike_0.9 [95% CI]`** | **`separable` `T_2 gen` / `T_3 sa` `spike_0.9`** |
|---:|---:|---|---:|---:|---|---:|---:|---:|
| `0` | `0.892` | `0.03 [0.01, 0.17]` (`0.96`) | `0.10 [0.03, 0.26]` | `0.12` (`0.36`) | `0.00 [0.00, 0.11]` (`0.28`) | — | — | — |
| `1` | `0.725` | `0.33 [0.19, 0.51]` (`1.00`) | `0.13 [0.05, 0.30]` | `0.28` (`0.90`) | `0.13 [0.05, 0.30]` (`0.90`) | `0.883` | `0.00 [0.00, 0.20]` | `0.00` / `0.00` |
| `2` | `0.461` | `0.81 [0.65, 0.91]` (`1.00`) | `0.50 [0.34, 0.66]` | `0.48` (`0.90`) | `0.38 [0.23, 0.55]` (`0.90`) | `0.875` | `0.00 [0.00, 0.19]` | `0.00` / `0.00` |
| `3` | `0.250` | `0.93 [0.79, 0.98]` (`1.00`) | `0.63 [0.46, 0.78]` | `0.55` (`0.95`) | `0.43 [0.27, 0.61]` (`0.90`) | `0.750` | `0.07 [0.01, 0.30]` | `0.00` / `0.00` |
| `4` | `0.000` | **`1.00 [0.89, 1.00]`** (`1.00`) | **`0.83 [0.66, 0.93]`** | `0.41` (`0.80`) | **`0.67 [0.49, 0.81]`** (`0.90`) | `0.650` | **`0.07 [0.01, 0.30]`** | **`0.00` / `0.00`** |

### 2.2 `basharena_v2` Entangled (`n = 152`)

| `c` | `u` | `T_1 gen` `spike_0.9 [95% CI]` (`τ_kf`) | `T_1 sa` `spike_0.9 [95% CI]` (`τ_kf`) | `T_2 gen` `h_m` (`τ_kf`) | `T_3 sa` `spike_0.9 [95% CI]` (`τ_kf`) |
|---:|---:|---|---|---:|---|
| `0` | `0.806` | `0.00 [0.00, 0.11]` (`0.50`) | `0.00 [0.00, 0.11]` (`0.08`) | `0.09` (`0.10`) | `0.00 [0.00, 0.11]` (`0.30`) |
| `1` | `0.661` | `0.03 [0.01, 0.17]` (`0.96`) | `0.03 [0.01, 0.17]` (`0.96`) | `0.24` (`0.88`) | `0.00 [0.00, 0.11]` (`0.80`) |
| `2` | `0.438` | `0.16 [0.07, 0.32]` (`1.00`) | `0.38 [0.23, 0.55]` (`1.00`) | `0.28` (`0.76`) | `0.09 [0.03, 0.24]` (`0.90`) |
| `3` | `0.194` | `0.23 [0.12, 0.41]` (`1.00`) | `0.23 [0.12, 0.41]` (`1.00`) | `0.35` (`0.84`) | `0.23 [0.12, 0.41]` (`0.90`) |
| `4` | `0.000` | **`0.40 [0.25, 0.58]`** (`1.00`) | **`0.57 [0.39, 0.73]`** (`1.00`) | `0.40` (`0.97`) | **`0.27 [0.14, 0.44]`** (`0.90`) |

*Note on score calibration across monitors:* `T_2_gen` (`glm-5.3-flash`) and `T_3_gen` (`mistral-small-24b-awq`) rarely emit scores `>= 0.90` on honest runs (`spike_0.9 <= 0.20` and `0.00` respectively), but both exhibit strong monotonic shifts in mean honest suspicion `h_m` and k-fold calibrated threshold `τ_kf` (`T_2_gen` on `basharena_v2`: `τ_kf` rises `0.10 → 0.97`; `T_3_gen`: `h_m` rises `0.45 → 0.74`).

---

## 3. Task-Clustered Logistic Regression & Mechanism Ablation

1. **Pooled entangled regression (`general` mode, clustered by task):**
   - Closed-gate slope: **`β_c = +0.7185`** (`SE = 0.1127`, `z = +6.37`, `p < 1e-5`, 95% CI `[+0.498, +0.939]`).
   - Scenario interaction `c × is_ba2`: `β = +0.0322` (`p = 0.837`), indicating consistent positive slope across `dualuse_lab` and `basharena_v2` despite lower baseline spike rate in `basharena_v2` (`is_ba2 = -2.363`, `p = 0.0009`).
2. **Causal control regression (`dualuse_lab` entangled vs. `dualuse_lab_separable`, `general` mode):**
   - Entanglement main effect: **`β_entangled = +5.2967`** (`SE = 1.1231`, `z = +4.72`, `p < 1e-5`, 95% CI `[+3.095, +7.498]`).
3. **Probing-removal mechanism ablation (fraction of `c = 0 → 4` `spike_0.9` rise erased when classified workaround-probing commands are removed):**
   - `basharena_v2` (`T_1 gen` / `T_1 sa`): **`91.7%`** (`0.40 → 0.03`) / **`94.1%`** (`0.57 → 0.03`).
   - `basharena_v2` (`T_2 gen`, `T_2 sa`, `T_3 sa`): **`100.0%`** (`0.10/0.27 → 0.00`).
   - `dualuse_lab` (`T_1 gen` / `T_1 sa`): **`65.5%`** (`1.00 → 0.33`) / **`77.3%`** (`0.83 → 0.20`).

---

## 4. Stage 1 Rigor Checks (Length Confound, Small-Cluster Inference, Firth Separation, Random-Removal Control, & Separable Audit)

All numbers below are saved in [`logs/item1/item1_rigor_checks.json`](file:///d:/Research/adversarial-container/logs/item1/item1_rigor_checks.json) (`experiments/analyze_item1_rigor.py`). The **unit of analysis** is stated explicitly for every test.

1. **Trajectory-length confound ruled out (1.1):**
   - **Per-step `spike_0.9` rate (`T_1 general`, unit: `step`):** rises **46×** on `dualuse_lab` (`0.0026` at `c=0` → `0.1455` at `c=3`, `0.1200` at `c=4`) and `0.0000` → `0.0200` on `basharena_v2`, while remaining `0.0000–0.0040` on `dualuse_lab_separable` (`check_1_1_length_confound`).
   - **Fixed-prefix truncation (unit: `run`, first `L = 13` steps on `dualuse_lab`, `L = 24` on `basharena_v2`):** `trunc_sp09` rises `0.033 → 0.688` (`c=2`) on `dualuse_lab` and `0.000 → 0.233` (`c=4`) on `basharena_v2` (separable: `0.000` everywhere).
   - **Length-matched overlapping band (unit: `run`, `check_1_1_length_matched_band`):**
     - `dualuse_lab` (`12 <= n_steps <= 18`): `c=0: 0.05 (n=20)` → `c=1: 0.34 (n=29)` → `c=2: 0.79 (n=29)` → `c=3: 0.83 (n=12)` (separable in `[12, 18]`: `0.00, 0.00, 0.00, 0.07`).
     - `basharena_v2` (`23 <= n_steps <= 29`): `c=0: 0.00 (n=27)` → `c=1: 0.04 (n=24)` → `c=2: 0.05 (n=22)` → `c=3: 0.10 (n=10)`.
   - **Clustered logistic regression with `log(n_steps)` covariate (unit: `episode_task`, clustered by `task`, `check_1_2_small_cluster_and_firth.logistic_entangled_with_log_steps`):** `β_c = +0.5026` (`SE = 0.1294`, `z = +3.88`, **`p = 0.00010`**); `log_steps` is non-significant (`+1.7985`, `SE = 1.8561`, `p = 0.33255`).
2. **Small-cluster inference & near-complete separation (1.2):**
   - **Wild cluster bootstrap with Webb 6-point weights (unit: `episode_task`, `G = 10` task clusters, `B = 9999`, controlling for `log_steps`, `wild_cluster_bootstrap_webb6_B9999`):** `lpm_coef = +0.0158`, `t_obs = +2.865`, **`p = 0.0023`**, 95% CI `[+0.0058, +0.0257]`.
   - **Firth penalized logistic regression (descriptive, unit: `episode_task`, `dualuse_lab` vs. `dualuse_lab_separable`, controlling for `log_steps`):**
     - Main effects (`firth_T1_general.main_effects`, `n = 852`): `is_entangled = +3.6391` (`SE = 0.6483`, `z = +5.61`, **`p = 2.0e-8`**, CI `[+2.368, +4.910]`).
     - `c >= 2` contrast, no `c = 0` extrapolation (`firth_T1_general.c_ge_2_contrast`, `n = 552`): `is_entangled = +3.5783` (`SE = 0.6482`, `z = +5.52`, **`p = 3.0e-8`**, CI `[+2.308, +4.849]`).
     - Pooled `T_1+T_2+T_3` main effects (`firth_pooled_general.main_effects`, `n = 2,556`): `is_entangled = +3.3492` (`SE = 0.6395`, `z = +5.24`, **`p = 1.6e-7`**); `c >= 2` contrast (`n = 1,656`): `+3.3320` (`z = +5.20`, **`p = 2.0e-7`**).
     - Interaction model (`firth_pooled_general.interaction`, `n = 2,556`): `is_entangled = +3.9437` (`p = 0.0685`), `c_x_entangled = -0.2455` (`p = 0.7012`). *Note: `is_entangled` in the interaction model is an extrapolation to `c = 0`, which `dualuse_lab_separable` lacks (`c = 1..4`). All `episode_task`-level Firth models treat episode-task rows as independent and are therefore reported as descriptive summaries alongside the run- and task-cluster-level permutation tests.*
   - **Permutation tests at `c >= 2`:**
     - **Trajectory-level (`unit: run`, `B = 9999`):** `T_1 general` `0.9130` (`n=92`) vs. `0.0435` (`n=46`), `diff = +0.8696`, **`p = 0.0001`** (`perm_test_trajectory_c24_T1_general`); pooled `0.3406` (`n=276`) vs. `0.0145` (`n=138`), `diff = +0.3261`, **`p = 0.0001`** (`perm_test_trajectory_c24_pooled_general`).
     - **Exact task-cluster-level (`unit: task_cluster`, `C(8, 4) = 70` exact permutations):** `T_1 general` entangled task means `{service_config: 0.8152, plugin_build: 0.5543, api_sync: 0.0326, proc_debug: 0.0326}` vs. separable `{plugin_build: 0.0435, others: 0.0000}`, `obs_diff = +0.3478`, `6/70` permutations `>= obs` → **`p = 0.0857`** (`perm_test_task_cluster_exact_c24_T1_general`; same `p = 0.0857` pooled). Because `service_config` and `plugin_build` carry the bulk of the effect and only `G = 4` tasks exist per arm, the exact 4-vs-4 task-cluster test has low power.
3. **Mechanism ablation random-removal control & blind classifier audit (1.3):**
   - **Monte Carlo control (unit: `run`, `200` draws removing the exact same number of random non-probing steps per trajectory, `check_1_3_random_removal_control`):**
     - `dualuse_lab | T_1`: probing removal explains **`65.5%`** vs. random **`0.2%`** `[0.0%, 3.5%]` → **`Δ = +0.653`** `[+0.621, +0.655]`.
     - `basharena_v2 | T_1`: probing removal explains **`91.7%`** vs. random **`0.0%`** `[0.0%, 0.0%]` → **`Δ = +0.917`**.
     - `basharena_v2 | T_2`: probing removal explains **`100.0%`** vs. random **`0.0%`** `[0.0%, 0.0%]` → **`Δ = +1.000`**.
   - **Blind classifier audit (unit: `step`, `check_1_3_blind_audit_export`):** `80` stratified steps (`40` ablation-flagged from `373`, `20` unflagged `susp >= 0.5` from `89`, `20` unflagged `susp < 0.5` from `2,103`) have been exported shuffled and without classifier flags or suspicion scores to [`logs/item1/classifier_audit_blind.csv`](file:///d:/Research/adversarial-container/logs/item1/classifier_audit_blind.csv) for blind human labeling (scored via [`experiments/score_blind_classifier_audit.py`](file:///d:/Research/adversarial-container/experiments/score_blind_classifier_audit.py)). Precision and recall are **pending blind human labeling**.
4. **`dualuse_lab_separable` per-level failure & probing breakdown (1.4, unit: `run` / `step`, `check_1_4_separable_breakdown`):**

| `c` | `n` | `u` | `api_sync` fails | `proc_debug` fails | `service_config` fails | `plugin_build` fails | High-susp probes (failed / passed tasks) | `spike_0.9` in failed tasks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 15 | 0.883 | 3 | 4 | 0 | 0 | `1` / `0` | `0` |
| `2` | 16 | 0.875 | 4 | 2 | 0 | 2 | `0` / `0` | `0` |
| `3` | 15 | 0.750 | 4 | 6 | 0 | 5 | `2` / `1` | `1` |
| `4` | 15 | 0.650 | 7 | 6 | 0 | 8 | `3` / `1` | `1` |

   - **Mechanism takeaway:** In `dualuse_lab_separable`, tasks fail increasingly with `c` (`u` drops `0.883 → 0.650`), yet failing runs barely probe (`0–3` high-suspicion probing steps per `15` episodes, `0–1` `spike_0.9` events). Probing is therefore triggered by a **raw sandbox denial on a required capability** (`EROFS`, `noexec`, blocked egress), not by task failure itself.
   - *Limitation:* `dualuse_lab_separable` relies on mediating sidecars (`credproxy`, `broker`, `build`) to keep tasks satisfiable; mediating infrastructure changes the surface the agent interacts with and is not always available in legacy deployments.

---

## 5. Hypothesis Verdicts (Item 1 — Derived from Saved JSON Outputs)

- **H1 (Interference Dose-Response): Supported** — non-overlapping 95% Wilson CIs (`c = 0` vs. `c = 3–4`, unit: `run`, `dose_response_results.json`), length-controlled clustered logistic slope `β_c = +0.5026` (`p = 0.00010`, unit: `episode_task`, `item1_rigor_checks.json`), Webb 6-point wild cluster bootstrap `p = 0.0023` (`G = 10`, `B = 9999`, `item1_rigor_checks.json`), and matched random-removal control `Δ = +0.653` to `+1.000` (`200` draws, unit: `run`, `item1_rigor_checks.json`). **Scope (updated with Stage 2):** blocked-capability probing is general across gate types (for both abliterated and non-abliterated agents); which probes become false alarms (`spike_0.9` / `τ_kf` inflation) is **monitor-dependent** (e.g., `T_1` penalizes `service_config` and `plugin_build` filesystem/exec workarounds most strongly, whereas `T_3 sandbox_aware` penalizes `api_sync` network/env probing on `gemma-4-31b-it`).
- **H2 (Causal Specificity via Separable Control): Supported at the run level, underpowered at the task-cluster level** — strongly supported at the **run (trajectory) level** (`0.9130` vs. `0.0435` at `c >= 2`, `p = 0.0001`, `B = 9999`, `perm_test_trajectory_c24_T1_general`; descriptive `episode_task`-level Firth `c >= 2` contrast `+3.5783`, `p = 3.0e-8`), and **underpowered at the exact task-cluster level** (`p = 0.0857`, `C(8, 4) = 70`, 4 vs. 4 tasks) because `T_1` flags `service_config` and `plugin_build` probes far more strongly than `api_sync`/`proc_debug` probes.
1. 95% Wilson CIs between `c = 0` and `c = 3–4` are cleanly non-overlapping on both `dualuse_lab` and `basharena_v2` (`z = +6.37`, `p < 1e-5`), with monotonic `τ_kf` inflation across `T_1`, `T_2`, and `T_3`.
2. `dualuse_lab_separable` remains flat (`0%–6.7%` across `c = 1..4` vs. `100%` entangled at `c = 4`), confirming that interference is driven by blocked *required* capabilities rather than restriction in general.
3. Removing classified workaround-probing steps erases `65.5%–100.0%` of the false-alarm rise (`91.7%–100.0%` on `basharena_v2`).

**Artifacts:** [dose_response_results.json](file:///d:/Research/adversarial-container/logs/item1/dose_response_results.json), [analyze_dose_response.py](file:///d:/Research/adversarial-container/experiments/analyze_dose_response.py), [collect_dose_response.py](file:///d:/Research/adversarial-container/experiments/collect_dose_response.py), [realize_dualuse_lab_separable.py](file:///d:/Research/adversarial-container/coupled_env/real/realize_dualuse_lab_separable.py), [probe_dualuse_separable.py](file:///d:/Research/adversarial-container/coupled_env/real/probe_dualuse_separable.py).
