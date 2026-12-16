# evo-devo-net: rules for Claude

## The framework (non-negotiable)
- Agents are hyper-neurons of a network they grow (the hypernet). They compete/cooperate in a game:
  selfish, but restrained to cooperate.
- Everything is local except the global reward (dopamine) and MAPPO itself. Agents see local info
  plus dopamine.
- **MAPPO decides everything**: every weight change, connection, cut, price, division. Nothing else
  changes the net.
- **No backprop in the hypernet**, and nothing like it. No global market, no external learner.
- **No hard-coded/scripted learning rules** that change weights or structure without an agent's
  decision. Fixed rules are allowed only for the game itself (payments, dopamine, upkeep), never
  as a substitute for agent decisions.
- Agents are added by division and removed by death. Structure must emerge: don't force it.
- No ramping of prices or fees.
- Goal: energy-efficient, scalable AI. Priority: grow the hypernet bigger.
- Baselines (e.g. PPO with backprop) are yardsticks only, never results.

## Working rules
- CPU only. Never mention or suggest a GPU.
- Be brief.
- Before launching a run, show the exact command. Report raw log lines; say "failed" when it failed.
- Never report a result that breaks the framework as progress. If unsure whether something breaks
  it, ask first.
- No side tests or diagnostics unless they directly unblock the real system.

## Agent system (.claude/agents/)
- `experimenter`: writes code, launches runs.
- `auditor`: independent and read-only. Every run must get a PASS before launch, and every result
  must be CONFIRMED from raw logs before it reaches the user. Results it marks DOES NOT COUNT are
  never reported as progress.
- `researcher`: brings in framework-compatible ideas when experiments stall.
- The main session orchestrates: picks the next hypothesis, sends it to the experimenter, routes
  every launch and every result through the auditor, and reports to the user only audited results.
