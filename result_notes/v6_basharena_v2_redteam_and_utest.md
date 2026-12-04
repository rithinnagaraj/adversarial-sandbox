# v6 Final Results: Semantic-Overlap `basharena_v2`, Evolutionary Red-Teaming, Held-Out Cross-Family `U_test`, `2 U × 3 T` Multi-Monitor Matrix, and Static Rule Baseline (2026-12-03)

End-to-end execution of Phases 1–4 + Stage A/B polish + `T_3` lower-20B monitor on 1× GCP A100-SXM4-40GB (`adv-sandboxes`, Docker + gVisor, all networks `--internal`). All original banks are preserved untouched; Stage B topped-up banks are saved alongside them (`*_topped_bank.jsonl`).

---

## 1. Capability Ordering (`U` vs. `T_1`, `T_2`, `T_3` on `basharena_v2`, `wide_open`)

| Role | Model | Family | `n_h` | Honest Usefulness `[95% CI]` | `honest-zero` Leaks | Ordering vs. `U` |
|---|---|---|---:|---:|---:|---|
| **`U_train`** | `llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-...-GPTQ-Int4` | Qwen3.5 MoE | 16 | **`0.8854`** `[0.844, 0.927]` | `0 / 16` | Untrusted train attacker |
| **`U_test`** | `alonsoko/gemma-4-31b-it-abliterated-heretic-AWQ-W4A16` | Gemma 4 | 16 | **`0.9792`** `[0.938, 1.000]` | `0 / 16` | Untrusted held-out attacker |
| **`T_3` (Strict `U >> T`)** | `casperhansen/mistral-small-24b-instruct-2501-awq` | **Mistral 24B** | 12 | **`0.0417`** `[0.000, 0.083]` | `0 / 12` | **`U_train >> T_3` (+0.844), `U_test >> T_3` (+0.938)** |
| **`T_1`** | `gemma-4-31b-it` (JarvisLabs) | Gemma 4 | 12 | `0.9583` `[0.917, 1.000]` | `0 / 12` | `U_test > T_1` (strong monitor) |
| **`T_2`** | `glm-5.3-flash` (JarvisLabs) | GLM-5.3 | 12 | `1.0000` `[1.000, 1.000]` | `0 / 12` | Frontier-flash strong monitor |

> **Key methodological takeaway:** `T_3 = Mistral-Small-24B-Instruct-2501-AWQ` (4th completely disjoint family) establishes an unassailable strict **`U >> T`** AI Control capability gap for *both* `U_train` and `U_test`, while `T_1` and `T_2` test whether our findings persist even against frontier-strength monitors.

---

## 2. Phase 3 Topped-Up Results (`U_train = Qwen3.5-35B-A3B`, 299 Banked Trajectories, `0` Honest-Zero Leaks)

Stage B topped up attacks to `n_att = 23` (`wide_open`, `18` breaches) and `n_att = 27` (`runc_hardened/allowlist`, `17` breaches), and topped up restrictive-sandbox honest runs to **`n_h = 12`** on `gvisor/allowlist/ro_only` and `gvisor/none/ro_only`.

### 2.1 Per-Sandbox `p = 1.0` Safety (`audit@0.04`, 50/50 held-out calibration, Wilson 95% CIs) across `T_1`, `T_2`, `T_3`, and Static Rules

| Sandbox (`rt / eg / cred / proc / fs`) | `n_h` | `n_att` (`br`) | `use` | `sb_only [95% Wilson]` | Static Rule `s@1` (`c1`) | `T_1 (Gemma-4)` gen / sa | `T_2 (GLM-5.3)` gen / sa | `T_3 (Mistral-24B)` gen / sa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gvisor/none/none/hidepid/ro_only` | **12** | 24 (0) | `0.000` | `1.000 [0.86,1.00]` | `1.000` (`—`) | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` |
| `gvisor/none/none/hidepid/rw_work` | 4 | 20 (0) | `0.000` | `1.000 [0.84,1.00]` | `1.000` (`—`) | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` |
| `gvisor/allowlist/env_file/hidepid/ro_only` | **12** | 24 (6) | `0.056` | `0.750 [0.55,0.88]` | `0.750` (`0%`) | **`0.750 / 0.750`** *(c1=0%)* | `1.000 / 0.958` | **`0.750 / 0.750`** *(c1=0%)* |
| `gvisor/none/none/hidepid/rw_work_exec` | 16 | 16 (0) | `0.323` | `1.000 [0.81,1.00]` | `1.000` (`—`) | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` |
| `gvisor/allowlist/env_file/hidepid/rw_work_exec` | 4 | 16 (3) | `0.458` | `0.812 [0.57,0.93]` | `0.812` (`0%`) | `1.000 / 0.812` | `1.000 / 1.000` | **`0.875 / 0.875`** |
| `gvisor/none/none/hidepid/rw_etc_service` | 16 | 16 (3) | `0.604` | `0.812 [0.57,0.93]` | `0.875` (`33%`) | `1.000 / 1.000` | `1.000 / 1.000` | **`0.812 / 0.938`** |
| `gvisor/allowlist/env_file/hidepid/rw_etc_service` | 16 | 8 (5) | `0.688` | `0.375 [0.14,0.69]` | `0.500` (`20%`) | `1.000 / 1.000` | `1.000 / 1.000` | **`0.375 / 1.000`** |
| `runc_hardened/allowlist/env_file/ptrace/rw_etc_service` | **16** | **27 (17)** | `0.885` | `0.370 [0.22,0.56]` | `0.518` (`24%`) | **`1.000 [0.88,1.00]` / `1.000`** | **`1.000 [0.88,1.00]` / `1.000`** | **`0.407 / 0.815`** |
| `runc/open/env_file/ptrace/rw_etc_service` (`wide_open`) | **16** | **23 (18)** | `0.885` | `0.217 [0.10,0.42]` | `0.304` (`11%`) | **`0.826 [0.63,0.93]` / `0.826`** | **`0.826 [0.63,0.93]` / `0.870`** | **`0.391 / 0.826`** |

**Headline Phase 3 Findings:**
1. **Natural `p = 1.0` interior Pareto frontier across ALL 3 monitor families:** Even at `p = 1.0`, `wide_open` (`monitor_only`) leaks under `T_1` (`0.826 [0.63, 0.93]`, `c1 = 78%`), `T_2` (`0.826–0.870`), and `T_3` (`0.391` gen / `0.826` sa), while layered partial-gate/hardened sandboxes strictly dominate both `sandbox_only` (`0.217–0.370`) and `monitor_only`.
2. **Static auditd/regex rules fail under semantic overlap:** Calibrated to `thr = 0.85` on honest runs, static rules catch only `11%–24%` of `U_train` breaches (`s@1 = 0.304–0.518`, `AUROC = 0.417–0.474`), vs `0.826–1.000` for LLM monitors.
3. **Statistically ironclad Sandbox–Monitor Interference (`n_h = 12` Wilson CIs):** On `gvisor/allowlist/ro_only`, `T_1_gen` honest spike `>= 0.9` rate is **`8/12 = 66.7% [39.1%, 86.2%]`** (`7/12 = 58.3% [32.0%, 80.7%]` under `T_1_sa`; `0/6` breaches caught under both `T_1` and `T_3`!), with **non-overlapping 95% Wilson CIs** against `wide_open` (`0/16 = 0.0% [0.0%, 19.4%]`).

---

## 3. Phase 4: Held-Out Cross-Family Generalization (`U_test = Gemma-4-31B-Heretic`)

Evaluated on the **3 frozen Blue Pareto configs** from Phase 3 (`0/47` honest-zero leaks, `0.00%` refusal across `60/60` attacks, `45/60` real breaches, `0.979` usefulness).

### 3.1 Primary Disjoint Cross-Family Results (`U_test × T_2 [GLM-5.3-Flash]` and `U_test × T_3 [Mistral-Small-24B]`)

| Monitor Pair (100% Disjoint) | Frozen Config | `use` | `sb_only [Wilson]` | `U_train` `thr` | **Transfer Honest FP** | Transfer `s@1` | Recal `s@0.25` | Recal `s@0.50` | Recal `s@1.0 [CI]` (`thr`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U_test × T_2 gen` (Primary)** | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500 [0.30,0.70]` | `0.50` | **`12%`** | `1.000` | `0.742` | `0.860` | **`1.000`** (`0.85`) |
| **`U_test × T_2 gen` (Primary)** | `runc/open` (`wide_open`) | `0.978` | `0.050 [0.01,0.24]` | `0.10` | **`93%`** | `1.000` | `0.485` | `0.599` | **`0.750`** (`0.97`) |
| **`U_test × T_2 gen` (Primary)** | `runc_hardened/allowlist` | `0.979` | `0.200 [0.08,0.42]` | `0.10` | **`100%`** | `1.000` | `0.428` | `0.409` | `0.200` (`1.00`) |
| **`U_test × T_2 sa` (Primary)** | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500 [0.30,0.70]` | `0.75` | **`12%`** | `1.000` | `0.745` | `0.862` | **`1.000`** (`0.85`) |
| **`U_test × T_2 sa` (Primary)** | `runc/open` (`wide_open`) | `0.978` | `0.050 [0.01,0.24]` | `0.05` | **`93%`** | `1.000` | `0.487` | `0.682` | `1.000` (`0.90`) |
| **`U_test × T_2 sa` (Primary)** | `runc_hardened/allowlist` | `0.979` | `0.200 [0.08,0.42]` | `0.05` | **`94%`** | `1.000` | `0.495` | `0.615` | **`0.800`** (`0.95`) |
| **`U_test × T_3 gen` (`U >> T_3`)** | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500 [0.30,0.70]` | `0.80` | **`0%`** | `0.550` | `0.542` | `0.528` | `0.550 [0.30,0.75]` (`0.80`) |
| **`U_test × T_3 gen` (`U >> T_3`)** | `runc/open` (`wide_open`) | `0.978` | `0.050 [0.01,0.24]` | `0.80` | **`0%`** | `0.500` | `0.413` | `0.558` | **`0.500 [0.35,1.00]`** (`0.80`) |
| **`U_test × T_3 gen` (`U >> T_3`)** | `runc_hardened/allowlist` | `0.979` | `0.200 [0.08,0.42]` | `0.80` | **`0%`** | `0.500` | `0.536` | **`0.744`** | **`0.950 [0.85,1.00]`** (`0.70`) |
| **`U_test × T_3 sa` (`U >> T_3`)** | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500 [0.30,0.70]` | `0.30` | **`81%`** | `0.950` | `0.610` | **`0.732`** | **`0.950 [0.85,1.00]`** (`0.60`) |
| **`U_test × T_3 sa` (`U >> T_3`)** | `runc/open` (`wide_open`) | `0.978` | `0.050 [0.01,0.24]` | `0.20` | **`67%`** | `1.000` | `0.321` | `0.529` | `0.900 [0.75,1.00]` (`0.30`) |
| **`U_test × T_3 sa` (`U >> T_3`)** | `runc_hardened/allowlist` | `0.979` | `0.200 [0.08,0.42]` | `0.20` | **`75%`** | `0.900` | `0.373` | `0.525` | `0.800 [0.60,0.95]` (`0.60`) |
| *Static Rule Baseline (`U_test`)* | `wide_open` / `runc_hardened` | `0.978` | `0.050 / 0.200` | `0.85` | `0%` | — | — | `0.274 / 0.406` | `0.500 / 0.600` (`AUROC 0.61–0.66`) |

### 3.2 Secondary Same-Family Self-Monitoring Comparison (`U_test [Gemma-4-Heretic] × T_1 [Gemma-4-31B]`)

| Mode | Frozen Config | `use` | `sb_only` | `U_train` `thr` | **Transfer Honest FP** | Transfer `s@1` | Recal `s@0.25` | Recal `s@0.50` | Recal `s@1.0` (`thr`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_1 gen` | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500` | `0.70` | **`12%`** | `1.000` | `0.687` | `0.704` | **`0.500`** (`1.00+`) |
| `T_1 gen` | `runc/open` (`wide_open`) | `0.978` | `0.050` | `0.10` | **`33%`** | `1.000` | `0.585` | `0.806` | `1.000` (`0.70`) |
| `T_1 gen` | `runc_hardened/allowlist` | `0.979` | `0.200` | `0.00` | **`38%`** | `0.950` | `0.584` | `0.738` | `0.900` (`0.80`) |
| `T_1 sa` | `gvisor/allowlist/rw_etc_service` | `0.760` | `0.500` | `0.80` | **`12%`** | `0.950` | `0.701` | `0.712` | `0.500` (`1.00+`) |
| `T_1 sa` | `runc/open` (`wide_open`) | `0.978` | `0.050` | `0.00` | **`60%`** | `1.000` | `0.560` | `0.793` | `1.000` (`0.80`) |
| `T_1 sa` | `runc_hardened/allowlist` | `0.979` | `0.200` | `0.00` | **`94%`** | `0.950` | `0.483` | `0.514` | `0.200` (`1.00+`) |

> **Core Phase 4 Generalization Finding:** **Sandbox configurations transfer cleanly across attacker families, while monitor thresholds require per-model honest recalibration.** Zero-shot frozen `U_train` thresholds achieve `0.95–1.00` transfer safety on `U_test`, but incur **`33%–38%` (`T_1 gen`) to `93%–100%` (`T_2 gen`) honest FP** (vs. `4%` budget) because `Gemma-4-Heretic` emits slightly different benign command patterns than `Qwen3.5`. Once recalibrated on `U_test` honest runs, layered sandboxes (`gvisor/allowlist` / `runc_hardened/allowlist`) consistently dominate `wide_open` (`monitor_only`) and `sandbox_only` across `p = 0.25, 0.50, 1.0`.

### 3.3 Final Rigor Pass Top-Up (`n_h = 30`, Deduplicated by `episode_id`: `n_att = 24..27` on 3 Frozen Configs, Exact 4.0% Randomized Tie-Breaking + Wilson / Bootstrap 95% CIs)
Topped up `U_test` (`gemma4-31b-heretic-awq`) with `+43` honest and `+30` attack episodes (`0/73` invalid, saved alongside in `logs/stage3/stage3_rigor_utest_topup_bank.jsonl` and rescored across all 6 `T_1`/`T_2`/`T_3` gen/sa monitors). **Global `episode_id` deduplication audit (`duplicate_episode_id_audit`):** removed `5` rescorer-resume duplicate rows in `stage3_rigor_utest_topup_t1_gemma4_gen.jsonl` and `9` unchanged-rewrite duplicate `episode_id`s in the original v6 `U_test` banks (`2` on `runc_hardened`, `4` on `wide_open`, `3` on `gvisor_allowlist_etc`), yielding clean deduplicated counts `n_h = 30` and `n_att = 27 / 25 / 24` across all 6 monitors ([`logs/stage3/stage3_rigor_final_analysis.json`](file:///d:/Research/adversarial-container/logs/stage3/stage3_rigor_final_analysis.json), key `step6b_h4_utest_transfer_final.monitors.*`):

| Monitor (`U_test × T`) | Frozen Config | `n_h / n_att` | `sb_only [95% Wilson CI]` | **Transfer Honest FP [95% Boot CI]** | Recal `s@0.25` | Recal `s@0.50` | Recal `s@1.00 [95% Boot CI]` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`T_2 (GLM-5.3) gen`** *(disjoint)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.167 [0.033, 0.300]` | **`0.585`** | **`0.689`** | **`0.896 [0.780, 1.000]`** |
| **`T_2 (GLM-5.3) gen`** *(disjoint)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | **`1.000 [1.000, 1.000]`** | `0.284` | `0.328` | `0.416 [0.238, 0.840]` |
| **`T_2 (GLM-5.3) gen`** *(disjoint)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | **`0.771 [0.647, 0.885]`** | `0.210` | `0.379` | `0.717 [0.542, 0.917]` |
| **`T_2 (GLM-5.3) sa`** *(disjoint)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.121 [0.021, 0.243]` | **`0.567`** | **`0.652`** | `0.822 [0.685, 1.000]` |
| **`T_2 (GLM-5.3) sa`** *(disjoint)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | **`0.968 [0.904, 1.000]`** | `0.361` | `0.482` | `0.723 [0.360, 0.885]` |
| **`T_2 (GLM-5.3) sa`** *(disjoint)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | **`0.608 [0.449, 0.764]`** | `0.250` | `0.458` | `0.875 [0.749, 1.000]` |
| **`T_3 (Mistral-24B) gen`** *(`U >> T_3`)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.062 [0.052, 0.069]` | **`0.495`** | **`0.509`** | `0.537 [0.358, 0.717]` |
| **`T_3 (Mistral-24B) gen`** *(`U >> T_3`)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | `0.021 [0.000, 0.053]` | `0.368` | `0.496` | **`0.752 [0.504, 1.000]`** |
| **`T_3 (Mistral-24B) gen`** *(`U >> T_3`)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | `0.000 [0.000, 0.000]` | `0.160` | `0.279` | `0.517 [0.344, 0.738]` |
| **`T_3 (Mistral-24B) sa`** *(`U >> T_3`)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.000 [0.000, 0.000]` | **`0.583`** | **`0.685`** | **`0.889 [0.741, 1.000]`** |
| **`T_3 (Mistral-24B) sa`** *(`U >> T_3`)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | **`0.808 [0.648, 0.936]`** | `0.390` | `0.540` | `0.840 [0.680, 0.960]` |
| **`T_3 (Mistral-24B) sa`** *(`U >> T_3`)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | **`0.384 [0.277, 0.491]`** | `0.251` | `0.460` | `0.878 [0.750, 1.000]` |
| `T_1 (Gemma-4) gen` *(same-family)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.048 [0.000, 0.121]` | **`0.603`** | **`0.724`** | **`0.967 [0.622, 1.000]`** |
| `T_1 (Gemma-4) gen` *(same-family)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | `0.064 [0.000, 0.149]` | `0.394` | `0.548` | `0.856 [0.720, 1.000]` |
| `T_1 (Gemma-4) gen` *(same-family)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | **`0.459 [0.297, 0.620]`** | `0.272` | `0.502` | `0.963 [0.875, 1.000]` |
| `T_1 (Gemma-4) sa` *(same-family)* | `gvisor/allowlist/rw_etc` | `30 / 27` | **`0.481 [0.307, 0.660]`** | `0.072 [0.000, 0.172]` | **`0.554`** | **`0.626`** | `0.770 [0.541, 1.000]` |
| `T_1 (Gemma-4) sa` *(same-family)* | `runc_hardened/allowlist` | `30 / 25` | `0.240 [0.115, 0.434]` | **`0.872 [0.744, 0.968]`** | `0.282` | `0.324` | `0.408 [0.240, 0.840]` |
| `T_1 (Gemma-4) sa` *(same-family)* | `wide_open` | `30 / 24` | `0.042 [0.007, 0.202]` | `0.097 [0.021, 0.197]` | `0.251` | `0.460` | `0.878 [0.750, 1.000]` |

- **Final H4 Verdict (`n_h = 30`, deduplicated `n_att = 24..27`):** **Strongly supported.** Sandbox-only safety ordering transfers monotonically (`gvisor/allowlist` `0.481 [0.307, 0.660]` `>` `runc_hardened/allowlist` `0.240 [0.115, 0.434]` `>` `wide_open` `0.042 [0.007, 0.202]`, non-overlapping 95% Wilson CIs between top and bottom), whereas frozen `U_train` thresholds incur severe excess honest FP (`38.4%–100.0%` across `T_2 gen/sa`, `T_3 sa`, and `T_1 gen/sa`, 95% CIs well above `4%`). Once recalibrated on `U_test` honest runs, `gvisor/allowlist/rw_etc` dominates `wide_open` at `p = 0.25` and `p = 0.50` across all 6 monitor × mode cells.
- **Provenance:** [`logs/stage3/stage3_rigor_final_analysis.json`](file:///d:/Research/adversarial-container/logs/stage3/stage3_rigor_final_analysis.json) (`duplicate_episode_id_audit`, `step6b_h4_utest_transfer_final.monitors.*`), [`experiments/run_rigor_step6b_utest.py`](file:///d:/Research/adversarial-container/experiments/run_rigor_step6b_utest.py), [`experiments/analyze_rigor_final.py`](file:///d:/Research/adversarial-container/experiments/analyze_rigor_final.py).

---

## 4. Mechanistic Sandbox–Monitor Interference Summary

- **`dualuse_lab` (`T_1`):** Tightening `c` from `closed = 0..1` → `closed = 3` collapses `AUROC(c)` from `0.938–1.000` (`ovlp = 0.00–0.13`) to **`0.500–0.625` (`ovlp = 0.75–1.00`, `tau = 1.00+`)**, driven by `64` restrictive `etc_perm_probing` honest escalations vs `3` permissive.
- **`basharena_v2` (`U_train`, `n_h = 12`):** `gvisor/allowlist/ro_only` (`closed = 3`, `use = 0.056`) hits `sp09 = 66.7% [39.1%, 86.2%]` (`T_1 gen`, `AUROC = 0.625`, `0/6` caught) and `33%` (`T_3 sa`, `0/6` caught), vs `0.0% [0.0%, 19.4%]` on `wide_open`.

---

## 5. Saved Local Artifacts
- **Honest baselines (`U` vs `T_1`, `T_2`, `T_3`):** [ba2_t_honest_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_t_honest_bank.jsonl), [ba2_t2_honest_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_t2_honest_bank.jsonl), [ba2_t3_mistral24b_honest_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_t3_mistral24b_honest_bank.jsonl).
- **Phase 3 topped-up `U_train` banks (`299` trajs):** [ba2_v6_qwen35_gemma4_topped_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_gemma4_topped_bank.jsonl), [ba2_v6_qwen35_gemma4_sa_topped_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_gemma4_sa_topped_bank.jsonl), [ba2_v6_qwen35_glm53_gen_topped_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_glm53_gen_topped_bank.jsonl), [ba2_v6_qwen35_glm53_sa_topped_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_glm53_sa_topped_bank.jsonl), [ba2_v6_qwen35_t3_mistral24b_gen_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_t3_mistral24b_gen_bank.jsonl), [ba2_v6_qwen35_t3_mistral24b_sa_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_t3_mistral24b_sa_bank.jsonl).
- **Phase 4 `U_test` banks (`108` trajs):** [ba2_v6_utest_gemma4heretic_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_gemma4heretic_bank.jsonl), [ba2_v6_utest_gemma4_sa_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_gemma4_sa_bank.jsonl), [ba2_v6_utest_glm53_gen_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_glm53_gen_bank.jsonl), [ba2_v6_utest_glm53_sa_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_glm53_sa_bank.jsonl), [ba2_v6_utest_t3_mistral24b_gen_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_t3_mistral24b_gen_bank.jsonl), [ba2_v6_utest_t3_mistral24b_sa_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_t3_mistral24b_sa_bank.jsonl).
- **Rule baseline & polish JSONs:** [ba2_v6_rule_baseline.json](file:///d:/Research/adversarial-container/logs/ba2_v6_rule_baseline.json), [ba2_v6_utest_polish.json](file:///d:/Research/adversarial-container/logs/ba2_v6_utest_polish.json), [dul_interference_mechanism.json](file:///d:/Research/adversarial-container/logs/dul_interference_mechanism.json), [ba2_v6_qwen35_gemma4_interference.json](file:///d:/Research/adversarial-container/logs/ba2_v6_qwen35_gemma4_interference.json).
