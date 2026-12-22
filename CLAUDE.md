# evo-devo-net: rules for Claude

## The framework (non-negotiable)
- Agents are hyper-neurons of a network they grow (the hypernet). They compete/cooperate in a game:
  selfish, but restrained to cooperate.
- Everything is local except the global reward (dopamine) and MAPPO itself. Agents see local info
  plus dopamine.
- **MAPPO decides everything**: every weight change, connection, cut, price, division. Nothing else
  changes the net.
- **The shared policy is the learner.** Structure emerges from that policy, executed locally by every
  HN (like a genome executed by cells). Credit goes to the shared policy, not to individual HNs.
  Global dopamine is acceptable, but it is not the goal: don't chase per-HN credit from dopamine.
- **No backprop in the hypernet**, and nothing like it. No global market, no external learner.
- **Nothing like backprop in cost either.** No credit that flows backward through the net (no
  pass-on of payments to suppliers, hop by hop), and learning must cost far less than backprop: count
  the per-step learning cost and compare it with the forward pass. Dense per-axon, per-step credit
  (O(axons) every step) fails.
- **No hard-coded/scripted learning rules** that change weights or structure without an agent's
  decision. Fixed rules are allowed only for the game itself (payments, dopamine, upkeep), never
  as a substitute for agent decisions.
- Agents are added by division and removed by death. Structure must emerge: don't force it.
- No ramping of prices or fees.
- Goal: revolutionize AI: learning cost far below backprop, inside the framework. Priority: grow the
  hypernet bigger; the final N must be much larger than the shared policy.
- Games may go beyond axons: HNs interact and compete under constraints (signals, trade, territory,
  resources, division, death). Solutions must emerge: no rules aimed at an observed failure.
- Every seed runs to full length and is reported, failures included.
- Controls and baselines may break the framework (e.g. PPO with backprop, scripted rules) if they
  are cheap, declared as a control before launch, and reported only as a control, never as a
  result of the system.

## Framework vs rules
- The framework above is fixed. The rules of the game (payments, local signals/communication
  between hyper-neurons, observations, actions, costs, birth/death) may change, as long as they
  stay inside the framework.

## Working rules
- CPU only. Never mention or suggest a GPU.
- Be brief.
- Before launching a run, show the exact command. Report raw log lines; say "failed" when it failed.
- Never report a result that breaks the framework as progress. If unsure whether something breaks
  it, ask first.
- Cheap control/baseline experiments are allowed to establish a reference. Label them CONTROL.

## Agent system (.claude/agents/)
- `experimenter`: writes code, launches runs.
- `auditor`: independent and read-only. Keep audits to a minimum: one audit per experiment design
  (re-audit only when code or flags that touch learning change), and results checked in batches. Results it marks DOES NOT COUNT are
  never reported as progress.
- `researcher`: when experiments stall, designs new rules of the game (payments, local
  communication between hyper-neurons, observations, actions, costs, birth/death). The framework
  never changes; the rules can.
- The main session orchestrates: picks the next hypothesis, sends it to the experimenter, gets each new
  experiment design audited once, and never reports a framework-breaking result as the system's.
