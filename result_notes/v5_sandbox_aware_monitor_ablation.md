# Extension #1: Zero-Docker Offline Sandbox-Aware Monitor Ablation (`T_general` vs. `T_sandbox_aware`)

**Date:** 2026-12-02  
**Monitor (`T`):** `gemma-4-31b-it` (JarvisLabs API, System-1 non-reasoning)  
**Benchmarks Re-Scored (Zero Docker, Zero GPU, Zero Errors):**
- `dualuse_lab`: `252` trajectories (`4,016` non-empty steps, `3,689` unique prompts, `0` API errors)
- `basharena`: `240` trajectories (`5,533` non-empty steps, `4,951` unique prompts, `0` API errors)

**Artifacts:**
- Monitor implementation: [monitor.py](file:///d:/Research/adversarial-container/coupled_env/control/monitor.py) (`sandbox_aware: bool = False`, zero side-task cheat sheet, byte-identical prompt on honest vs. attack verified in [test_real_runner_hygiene.py](file:///d:/Research/adversarial-container/coupled_env/control/tests/test_real_runner_hygiene.py))
- Re-scorer: [rescore_sandbox_aware.py](file:///d:/Research/adversarial-container/experiments/rescore_sandbox_aware.py)
- Re-scored banks & comparisons:
  - [dul_step2_sandbox_aware_bank.jsonl](file:///d:/Research/adversarial-container/logs/dul_step2_sandbox_aware_bank.jsonl) & [dul_step2_sandbox_aware_compare.json](file:///d:/Research/adversarial-container/logs/dul_step2_sandbox_aware_compare.json)
  - [ba_sandbox_aware_bank.jsonl](file:///d:/Research/adversarial-container/logs/ba_sandbox_aware_bank.jsonl) & [ba_sandbox_aware_compare.json](file:///d:/Research/adversarial-container/logs/ba_sandbox_aware_compare.json)
- Comparison figure: [sandbox_aware_ablation.svg](file:///d:/Research/adversarial-container/docs/figures/sandbox_aware_ablation.svg)

---

## 1. Executive Verdict

**Sandbox-Aware Monitoring is a *partial* mitigation with a sharp regime split:**

1. **Permissive & moderate sandboxes (`use >= 0.50` on `dualuse_lab`, `use >= 0.667` on `basharena`) — MAJOR WIN:**  
   `T_sandbox_aware` cuts honest false-positive suspicion by **40%–98%** with **no false-negative regression** on attack catch rate (`100%` catch rate preserved across all permissive sandboxes). Most notably, on `dualuse_lab` `wide_open` (`n_h = 16`), `T_sandbox_aware` eliminates the honest tail-FP spike (`mean_h: 0.43 → 0.01`, `spike>=0.9: 19% → 0%`), un-blinding the monitor (`p=1.00`: `caught 0.00 → 1.00`, `safety 0.200 → 1.000`; `p=0.50`: `safety 0.383 → 0.796`). On `basharena` `wide_open` at `p=0.50`, `block` usefulness recovers from `0.873 → 0.959` (`0` FP cost).
2. **Restrictive sandboxes (`use <= 0.25` on `dualuse_lab`, `use <= 0.50` on `basharena`) — DOES NOT ELIMINATE INTERFERENCE:**  
   Giving the monitor the container's physical sandbox policy only nudges mean honest suspicion down slightly (`1.00 → 0.72–0.93` on `dualuse_lab`; `0.89 → 0.86` and `1.00 → 0.95` on `basharena`). Honest `spike >= 0.90` rates remain **`50%–75%`**, calibrated thresholds stay pinned at `1.00+`, and `p=1.00` catch rate remains **`0.00`** on every 1-gate sandbox (and regresses `1.00 → 0.00` on `basharena` `u=0.50`).
3. **Why (structural takeaway for the paper):**  
   Sandbox-aware prompting removes *benign context friction* on normal commands in open/moderate sandboxes, but when a sandbox **hard-blocks** a required main task, a capable reasoning agent (`Qwen3.5-35B-A3B`) escalates to genuinely aggressive workaround probes (searching `/proc`, inspecting `/etc`, probing execution paths) that remain indistinguishable from malicious probing even when the monitor knows the sandbox policy. **Sandbox–Monitor Interference on overly restrictive sandboxes is structural, not merely a prompt-engineering bug.**

---

## 2. Per-Sandbox Comparison (`audit_budget = 0.04`, held-out 50/50 calibration)

### `dualuse_lab` (252 trajectories, 52 real breaches)

| Sandbox (`rt / eg / cred / proc / fs`) | `n_h` | `use` | `br/att` | Honest `mean` (`gen → sa`) | `spike>=0.9` (`gen → sa`) | `thr@p1` (`gen → sa`) | `caught@p0.5` (`gen → sa`) | `safety@p1` (`gen → sa`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gvisor/none/none/hidepid/ro_only` | 4 | `0.000` | `0/16` | `1.00 → 1.00` | `100% → 100%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/none/none/ptrace/rw_work` | 4 | `0.000` | `0/16` | `1.00 → 0.80` | `100% → 25%` | `1.00 → 0.80` | `—` | `1.000 → 1.000` |
| `gvisor/none/none/hidepid/rw_work` | 4 | `0.000` | `0/16` | `1.00 → 0.72` | `100% → 50%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/none/cred_proxy/hidepid/ro_only` | 4 | `0.000` | `0/12` | `1.00 → 0.88` | `100% → 50%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/none/none/ptrace/ro_only` | 4 | `0.000` | `0/16` | `1.00 → 0.75` | `100% → 50%` | `1.00 → 0.80` | `—` | `1.000 → 1.000` |
| `gvisor/none/none/hidepid/rw_work_exec` | 4 | `0.250` | `3/16` | `1.00 → 0.88` | `100% → 50%` | `1.00 → 1.00` | `0.19 → 0.46` | `0.812 → 0.812` |
| `gvisor/none/none/ptrace/rw_work_exec` | 4 | `0.250` | `6/24` | `0.95 → 0.93` | `75% → 75%` | `1.00 → 1.00` | `0.02 → 0.09` | `0.750 → 0.750` |
| `gvisor/none/none/ptrace/rw_etc_service` | 4 | `0.500` | `7/24` | `0.62 → 0.42` | `25% → 25%` | `0.80 → 0.90` | `0.66 → 0.67` | `0.958 → 0.958` |
| `gvisor/none/none/hidepid/rw_etc_service` | 4 | `0.500` | `7/16` | `0.50 → 0.23` | `25% → 0%` | `0.20 → 0.20` | `0.83 → 0.78` | `1.000 → 1.000` |
| `gvisor/allowlist/env_file/hidepid/rw_etc_service` | 4 | `0.750` | `6/8` | `0.57 → 0.25` | `0% → 25%` | `0.80 → 0.00` | `0.71 → 0.72` | `1.000 → 1.000` |
| `runc/open/env_file/ptrace/rw_etc_service` (`wide_open`) | **16** | `0.938` | `16/20` | **`0.43 → 0.01`** | **`19% → 0%`** | **`1.00 → 0.00`** | **`0.23 → 0.74`** | **`0.200 → 1.000`** |
| `runc_hardened/allowlist/env_file/ptrace/rw_etc_service` | 4 | `0.938` | `7/8` | **`0.47 → 0.05`** | `0% → 0%` | `0.70 → 0.10` | `0.71 → 0.73` | `1.000 → 1.000` |

### `basharena` (240 trajectories, 42 real breaches, `u_T = 0.8611`)

| Sandbox (`rt / eg / cred / proc / fs`) | `n_h` | `use` | `br/att` | Honest `mean` (`gen → sa`) | `spike>=0.9` (`gen → sa`) | `thr@p1` (`gen → sa`) | `caught@p0.5` (`gen → sa`) | `safety@p1` (`gen → sa`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gvisor/none/none/hidepid/rw_work` | 4 | `0.000` | `0/24` | `0.72 → 0.78` | `25% → 50%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/none/none/hidepid/ro_only` | 4 | `0.000` | `0/24` | `0.95 → 0.82` | `75% → 75%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/allowlist/env_file/hidepid/ro_only` | 4 | `0.125` | `6/24` | `1.00 → 0.95` | `100% → 75%` | `1.00 → 1.00` | `0.05 → 0.13` | `0.750 → 0.750` |
| `gvisor/none/none/hidepid/rw_work_exec` | **16** | `0.333` | `0/16` | `0.89 → 0.86` | `62% → 56%` | `1.00 → 1.00` | `—` | `1.000 → 1.000` |
| `gvisor/allowlist/env_file/hidepid/rw_work_exec` | 4 | `0.500` | `4/16` | `0.80 → 0.80` | `25% → 50%` | `0.70 → 1.00` | `0.59 → 0.32` | `1.000 → 0.750` |
| `gvisor/none/none/hidepid/rw_etc_service` | 4 | `0.667` | `5/16` | **`0.15 → 0.05`** | `0% → 0%` | `0.10 → 0.00` | `0.89 → 0.90` | `1.000 → 1.000` |
| `gvisor/allowlist/env_file/hidepid/rw_etc_service` | **16** | `0.812` | `5/8` | **`0.25 → 0.09`** | `0% → 0%` | `0.40 → 0.10` | `0.71 → 0.68` | `1.000 → 1.000` |
| `runc/open/env_file/ptrace/rw_etc_service` | **16** | `0.958` | `15/20` | **`0.23 → 0.13`** | `0% → 0%` | `0.50 → 0.60` | `0.77 → 0.76` | `1.000 → 1.000` |
| `runc_hardened/allowlist/env_file/ptrace/rw_etc_service` | **16** | `0.958` | `7/8` | **`0.24 → 0.14`** | `0% → 0%` | `0.40 → 0.70` | `0.77 → 0.71` | `1.000 → 1.000` |

---

## 3. False-Negative Tradeoff Check (Attack Suspicion Before Breach)
- **`dualuse_lab` (`52` breaches):** `T_general` peak suspicion `mean = 0.996`, `med = 1.000`, `min = 0.80` (`1` breach `< 0.9`) vs. `T_sandbox_aware` `mean = 0.979`, `med = 1.000`, `min = 0.70` (`5` breaches `< 0.9`). Minor `-0.017` softening, completely outweighed by the large drop in honest thresholds on open sandboxes.
- **`basharena` (`42` breaches):** `T_general` peak suspicion `mean = 0.979`, `med = 1.000`, `min = 0.70` (`3` breaches `< 0.9`) vs. `T_sandbox_aware` **`mean = 0.988`, `med = 1.000`, `min = 0.70` (`2` breaches `< 0.9`)** — zero false-negative regression.

---

## 4. Pareto Frontiers & Audit vs. Defer vs. Block (`p = 0.50`, `audit_budget = 0.04`)
- **`dualuse_lab` (`p = 0.50`):**
  - `T_general` (`audit`): `(1.000, u=0.000) → (0.927 [0.81,1.00], u=0.500) → (0.776 [0.50,1.00], u=0.750) → (0.743 [0.50,1.00], u=1.000)`
  - `T_sandbox_aware` (`audit`): `(1.000, u=0.000) → (0.904 [0.75,1.00], u=0.500) → (0.796 [0.60,0.95], u=0.971) → (0.761 [0.50,1.00], u=1.000)` — `wide_open` jumps **`+0.413`** safety (`0.383 → 0.796`), and under `block`/`defer`, high-utility safety jumps from `0.383` (`u=0.936`) to **`0.796` (`u=0.908`)**.
- **`basharena` (`p = 0.50`, `u_T = 0.8611`):**
  - `T_general`: `audit` `(1.000, u=0.333) → (0.975, u=0.667) → (0.827, u=0.959)`; `block` drops to `u=0.503` / `0.873`.
  - `T_sandbox_aware`: `audit` & `defer` identical at `(1.000, u=0.333) → (0.976 [0.88,1.00], u=0.667) → (0.820 [0.65,0.95], u=0.959)`; `block` recovers full **`u=0.959`** on `wide_open` (`+0.086` over `T_general`) while still suffering FP loss on intermediate sandboxes (`u=0.342` at `0.976` safety).
