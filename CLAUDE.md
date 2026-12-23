# evo-devo-net: rules for Claude

## The framework (non-negotiable)
- **The shared policy is the learner (the genome).** One small policy is shared by every
  hyper-neuron (HN). Each HN runs it locally to decide what to do. Structure emerges from that
  policy, executed locally by every HN, like a genome executed by cells.
- **The shared policy is trained by ES** (evolution strategies) on the global reward: antithetic
  +/- perturbations of the policy, every HN of a body running the same perturbed policy, update
  weighted by the returns. Credit goes to the shared policy, never to individual HNs. Per-HN
  credit, payments or statistics as a learning signal are not the goal: don't chase them.
- **The shared policy decides everything** that changes the net: every weight change, connection,
  cut, bias, division, death. Nothing else changes the net.
- Everything an HN sees is local, plus the global dopamine (reward signal), which HNs may observe.
- **No backprop in the hypernet**, and nothing like it. No external learner besides ES on the
  shared policy. No credit that flows backward through the net.
- **Learning cost far below backprop.** Count the per-step learning cost (ES update, policy calls)
  against the forward pass. Target < 0.1x forward, falling as N grows (BPTT is ~2x forward at any N).
- **No hard-coded/scripted rules** that change weights or structure without the policy's decision.
  Fixed rules are allowed only as game rules (costs, I/O, episode structure) or as part of the task.
- HNs are added by division and removed by death (both policy actions). Structure must emerge:
  don't force it (no built-in oscillators, inhibition, wiring templates, inherited wiring).
- No ramping of costs or fees. No rules aimed at an observed failure.
- **N must be much larger than the shared policy** (N >> P).
- Every seed runs to full length and is reported, failures included.
- Controls/baselines may break the framework only if cheap, declared CONTROL before launch, and
  reported only as a control.

## Nomenclature
- **Task** = the environment the net is scored on (cheetah, MinAtar SpaceInvaders, ...).
- **Game** = the rules between HNs (observations, actions, neuron model, signals, costs, birth/death,
  I/O layout, episode structure). Researchers propose games; tasks are chosen by the main session.

## Current task: Humanoid Genome (branch `pixel-genome`)
- **Task (main session, 2026-12-23):** gymnasium Humanoid-v5 (348 inputs, 17 actions, dense reward):
  the harder sibling of the cheetah, where the genome worked. ES is known to solve it in ~24M steps
  (ARS, Salimans ES). Next: dm_control dog-run (223 in, 38 out). MinAtar closed (see brief).
- **Genome:** same as the cheetah full run (morph, birth2, bundle WIRE + count head, multi-divide,
  norm, elite_ga + rs-init): one sensor HN per input, one motor HN per action, ~16 hidden.
- **Yardstick (CONTROL, FROZEN 2026-12-23):** PPO 5M, deterministic held-out 16: 256x256 s0 536.19, s1 600.89 -> Y = 568.5, threshold 446.3. Also report vs PPO h8 (874.37/679.95 -> 777.2, 0.785x = 610.1), since h8 beat 256x256. PPO is unconverged (falls at 63-260 steps): weak yardstick.
- **Success:** held-out mean >= 0.785 x Y in every seed, N >> P, learning cost < 0.1x forward,
  within 24M env steps per seed.
- **Pre-checks never gate a task.** Any check or control must pass on the cheetah first.

## Roadmap (USER, 2026-12-23)
- Current phase: optimize score, cost and N/P together; work very hard, then settle on the best
  solution found and compare it to PPO.
- Next phase (later): evolution -> development -> PPO on the developed net. Goal: evolve, through
  development, the topology that minimizes PPO's cost (and maximizes its score) on the final net.

## Framework vs rules
- The framework above is fixed. The rules of the game (HN observations, actions, neuron model,
  signals between HNs, costs, birth/death, episode structure) may change, as long as they stay
  inside the framework.

## Working rules
- CPU only (4 cores). Never mention or suggest a GPU.
- Be brief.
- Before launching a run, show the exact command. Report raw log lines; say "failed" when it failed.
- Never report a result that breaks the framework as progress. If unsure, ask first.
- No new controls unless a specific question needs one (cheap, declared CONTROL before launch).
- (USER) When a task looks promising, keep exploring it: no early drops on pre-checks or one failed round.
- (USER) Costs must stay low, observation costs included: count every observation op in learn cost; change the game if needed.
- (USER) Cost < 0.1x and N >> P are FINAL GOALS, not gates: never drop a task or game on them. Objectives, in order: maximize score, minimize cost, maximize N/P.

## Agent system (.claude/agents/) and exploration loop
- Agents read `docs/brief.md` (short status) and only the code they need. Reports <= 15 lines.
- `researcher`: proposes a ranked batch of 3 games (rules, not framework), each with a cheap
  falsifying pre-check. New batch only when the last is used up. New ideas may be added any time
  if they stay inside the framework.
- `auditor`: independent, read-only. One audit per game design (re-audit only when code or flags
  that touch learning change); results checked in batches. DOES NOT COUNT results are never
  reported as progress.
- `experimenter`: one job per game: build, tests, pre-check/smoke with measured cost. Fixes go to
  the same agent, not a new spawn.
- Main session: orchestrates, picks tasks, does small jobs itself, one game in flight at a time.
- Per game: audit -> build -> pre-check -> screen (2 seeds) -> full run (4 seeds) if it passes.
  Drop after one failed round unless it is a clear bug.
- Stop: success (above); a task is hopeless = 3 batches (9 games) fail on it with no partial signal
  (then pick the next task); a partial
  signal (some seeds beat the trend, or N grows with return holding) earns one follow-up batch.
