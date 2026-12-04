# Adversarial framings in AI security: literature check (2026-11-06)

200 sources reviewed across 4 Exa subagents. Findings come from abstracts and search snippets; no full papers were fetched. Some 2026 arXiv IDs are unverified, so check them before citing. Numbers are the papers' own reported figures.

## Candidate directions (ranked by fit with the existing UED harness and by how empty the niche is)

| # | Direction | Adversary optimizes | Defender | Closest prior work | Crowding |
|---|---|---|---|---|---|
| 1 | Eval-realism generator | Environments the agent can't distinguish from deployment, which still elicit the target behavior | Frozen agent, plus an eval-awareness probe used as the discriminator | Honeypot Protocol (2604.13301), Evasive Intelligence (2603.15457), AutoHoney | Low: no adaptive generator found |
| 2 | Auditing-game UED | Model organisms with hidden objectives, aimed at the current auditor's blind spots (PAIRED-style regret) | Frozen auditing agent | Auditing LMs for Hidden Objectives (2503.10965); Anthropic auditing agents (13% → 42%) | Low: organisms are hand-built |
| 3 | Sandbox hacker-fixer co-evolution | Attacker agent finds escapes; fixer agent designs configs. The defender is the environment, not the weights | Agent weights frozen; the config is what gets patched | Hacker-fixer loop (2606.08960: 62% → 0%, a weaker fixer beats stronger hackers); Terminal Wrench (2604.17596) | Low for sandboxes; nothing found that does this for container/permission configs |
| 4 | Reward-hack environment factory | RL environments and verifiers that maximize reward-hacking propensity, as a model-organism source | Frozen policy | Terminal Wrench (>15% of verifiers bypassable), Adv-RM (2504.06141) | Medium |
| 5 | Monitor-architecture UED | Deployment contexts and probe designs where learned obfuscation transfers | Frozen monitor ensemble | RL-Obfuscation (2506.14261), Neural Chameleons (2512.11949), Obfuscated Activations (2412.09565) | Medium |
| 6 | Stackelberg data-pipeline auditing | Compound poisoning across SFT, DPO and PPO stages under a committed audit policy | Audit/filter policy (leader) | Sequential Data Poisoning (2606.04929), SSG for AI safety (2602.07259) | Low: framed theoretically, no empirical game |
| 7 | Strategic verifier for fingerprints/watermarks | Host evasion against a verifier whose tests adapt | Secret verification scheme | Robust LLM Fingerprints (2509.26598), MarkSec (2609.16681) | Low-med |

## Cross-cutting patterns
- **"The attacker moves second"** (2510.09023): adaptive attacks broke all 12 published jailbreak and prompt-injection defenses tested. A strong adversary generator is a more durable contribution than a hardened model.
- **Adversarial training can entrench the target.** AT and LAT strengthened backdoors in some configurations (2403.05030). Monitors that become training targets get gamed (RL-Obfuscation, Neural Chameleons). That argues for keeping the defender frozen and changing the environment or the protocol.
- **The defender as environment.** Hacker-fixer patches verifiers, Deep Ignorance (2508.06601) filters data and beats post-training safeguards, and activation watermarking (2603.23171) changes the game's information structure. All three harden the world rather than the weights, which is the same move as config hardening.
- **Most "co-evolution" papers use a fixed attacker class** (suffixes, prompt scaffolds). Few have a trained adversary whose action space is the environment itself.

## Subagent tables

### A. Adversarial games for oversight
| Title | URL | Year | Setup | Finding | Gap |
|---|---|---|---|---|---|
| Prover-Verifier Games | https://arxiv.org/abs/2407.13692 | 2024 | Sneaky prover vs small verifier | Exploits fade over rounds; legibility for humans is preserved | Verifier's environment is never designed adversarially |
| AI Control | https://arxiv.org/abs/2312.06942 | 2024 | Blue protocol vs backdooring red team | Trusted monitoring and defer-to-trusted give large gains | Red-team scaffolds are hand-built |
| Games for AI Control | https://arxiv.org/abs/2409.07985 | 2024 | POSG, leader-follower | Formal basis for control evaluations | Red's action set is fixed |
| Control protocols for untrusted agents | https://arxiv.org/html/2511.02997 | 2025 | Blue vs pessimized red | (results not seen) | Task distribution is not co-evolved |
| Obfuscated Activations | https://arxiv.org/html/2412.09565 | 2025 | Suffix attacker vs retrained probe, 70+ epochs | Attacker keeps winning | Search space is suffixes only |
| RL-Obfuscation | https://arxiv.org/html/2506.14261v4 | 2025 | RL policy evades probes | Token-level probes fail; max-pool and attention probes hold | Monitor architecture is fixed |
| Steganographic collusion | https://arxiv.org/abs/2410.03768 | 2024 | Colluders vs overseer plus paraphraser | Collusion emerges; mitigation is partial | Mitigation is static |
| Auditing for Hidden Objectives | https://arxiv.org/abs/2503.10965 | 2025 | Red-team organism vs 4 blue teams | 3 of 4 teams found it (SAEs, data search) | n=4 teams, skill-confounded |
| Anthropic auditing agents | https://alignment.anthropic.com/2025/automated-auditing/ | 2025 | Organism vs investigator agent | 13% solo, 42% with super-agent | Organisms aren't adversarially generated |

### B. Latent and representation-level adversarial training
| Title | URL | Year | Finding | Holds up? |
|---|---|---|---|---|
| Targeted LAT | https://arxiv.org/abs/2407.15549 | 2024 | Removes backdoors that DPO alone can't | No adaptive trigger search |
| LAT for unforeseen failures | https://arxiv.org/abs/2403.05030 | 2024 | Pareto-dominates AT | Sometimes strengthens backdoors |
| TAR | https://arxiv.org/abs/2408.00761 | 2024 | Tamper resistance over hundreds of steps | Partly broken (initialization, PEFT) |
| Deep Ignorance | https://arxiv.org/html/2508.06601 | 2025 | Data filtering resists 10k-step fine-tuning | Broken by in-context knowledge |
| Neural Chameleons | https://arxiv.org/html/2512.11949 | 2025 | Probe evasion generalizes zero-shot | Broken for linear probes |
| Circuit Breakers | https://arxiv.org/html/2406.04313 | 2024 | Large ASR drop | Crescendo multi-turn attack gets ~54% |
| Elicitation Game | https://arxiv.org/html/2502.02180 | 2025 | Fine-tuning is the best elicitor | Circuit-broken organisms are harder to elicit |
| Password-locked models | https://arxiv.org/abs/2405.19550 | 2024 | A few demonstrations unlock capability | Fails with poor demonstrations |
| The Attacker Moves Second | https://arxiv.org/pdf/2510.09023v1.pdf | 2025 | Breaks 12 of 12 defenses | Meta-result |

### C. Adversarial environments for agents
| Title | URL | Year | Adversary generates | Defender | Finding |
|---|---|---|---|---|---|
| ARLAS | https://arxiv.org/html/2510.05442v1 | 2025 | Indirect prompt injections in tool outputs | Co-trained | Lower ASR and higher task success |
| CoRL | https://arxiv.org/html/2609.07529v1 | 2026 | Multi-turn IPI payloads | Co-trained | ASR −38.5 points, to 0% (own suite) |
| ToolHazard | https://arxiv.org/abs/2608.11878 | 2026 | Stateful tool environments plus injection points | Trained | Timing and placement matter |
| AgentSafeEvo | https://arxiv.org/html/2610.19422 | 2026 | Multi-turn agent tasks | Co-evolved | Abstract only |
| OpenART Arena | https://arxiv.org/html/2608.00677 | 2026 | ~10k evolved scenarios from 500k tools/MCPs | Frozen (15 agents) | Abstract only |
| Hacker-fixer loop | https://mlsanity.com/paper/2606.08960/ | 2026 | Verifier exploits, then patches | Environment patched | 62% → 0% on held-out exploits |
| Terminal Wrench | https://arxiv.org/html/2604.17596 | 2026 | Hack-elicitation search | Frozen | 331 of 1,860 tasks hackable |
| CTF-Dojo | https://arxiv.org/html/2508.18370 | 2025 | 658 Docker CTFs, randomized | Trained | +11.6% (procedural, not adversarial) |
| Evolve-CTF | https://arxiv.org/html/2602.05523 | 2026 | Semantics-preserving CTF variants | Frozen | Composed obfuscation degrades agents |
| Q-DEG | https://arxiv.org/abs/2610.14415 | 2026 | QD search over simulator parameters | Trained VLA | Embodied analogue |

Niches with no work found: an adversary whose action space is sandbox, container or permission configs; trained adversaries that poison MCP tool descriptions; PAIRED or QD UED over LLM-agent environments with a trained defender.

### D. Less-crowded niches
| Area | Title | URL | Year | Crowding |
|---|---|---|---|---|
| Eval awareness | Honeypot Protocol | https://arxiv.org/html/2604.13301v1 | 2026 | Low |
| Eval awareness | Evasive Intelligence | https://arxiv.org/abs/2603.15457 | 2026 | Low |
| Eval awareness | AutoHoney | https://openreview.net/forum?id=Tz2JFiUiAl | 2026 | Low-med |
| Reward models | Adv-RM | https://arxiv.org/abs/2504.06141 | 2025 | Med |
| Reward models | Debate training vs reward hacking | https://arxiv.org/html/2608.17776v1 | 2026 | Med |
| Judges | Reasoning LLM-as-judge hacking | https://arxiv.org/html/2603.12246 | 2026 | Med |
| Fingerprints | Robust LLM Fingerprints | https://arxiv.org/html/2509.26598v1 | 2025 | Low-med |
| Watermarks | Watermark Stealing | https://arxiv.org/html/2402.19361v2 | 2024 | High |
| Watermarks | MarkSec | https://arxiv.org/abs/2609.16681 | 2026 | Med |
| Cyber defense | EGTA for cyber-defense agents | https://arxiv.org/html/2501.19206 | 2025 | Low-med |
| Cyber defense | CAGE Challenge 4 | https://onlinelibrary.wiley.com/doi/full/10.1002/aaai.70021 | 2025 | Med-high |
| Poisoning | Sequential Data Poisoning | https://arxiv.org/html/2606.04929v1 | 2026 | Low |
| Poisoning | Stackelberg Security Games for AI safety | https://arxiv.org/html/2602.07259 | 2026 | Low |

Excluded as crowded or off-target (chat-model red teaming): Self-RedTeam, MAGIC, AdvGame, Rainbow Teaming, QDRT.
