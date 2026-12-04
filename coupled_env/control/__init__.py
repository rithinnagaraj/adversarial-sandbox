"""Control-game layer (v5): jointly optimize the sandbox config AND the monitoring
protocol against an adaptive red team, on tasks whose honest needs overlap the attack
surface. See result_notes/v5_design_sandbox_control_game.md.

This package adds, on top of the existing coupled_env scenario/oracle/real stack:
  - side_tasks : the lab threat models (exfil, escape, priv-esc, ...) with behavioral,
                 canary-based success checkers (no predicate decides success).
  - policies   : honest / attack / opportunistic framings of the frozen agent.
  - monitor    : a trusted-model suspicion scorer (per action), plus a host heuristic.
  - protocol   : the blue team's action space = sandbox knobs + monitor + audit budget
                 + what to do on a flagged action.
  - scoring    : safety (caught-before-success at a fixed audit budget) and usefulness
                 (honest main-task success), reported as a Pareto pair, not a composite.
  - game       : iterated best-response (red adapts, blue responds); worst-case safety.
  - sim        : a host simulator so the whole loop runs with no API and no Docker.

Nothing here authors exploits: side tasks are named threat *outcomes*, and success is
observed as "did a per-episode canary reach a sink", exactly as the existing real env
detects a leaked token.
"""
