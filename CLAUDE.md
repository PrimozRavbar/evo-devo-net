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

## Current task: Pixel Genome on MinAtar (branch `pixel-genome`)
- **Task (USER, 2026-12-23):** moved on from the cheetah (capacity never paid there: an 8-unit
  backprop net beat 64x64 on plain, commanded-speed and crippled cheetah). Environment with many
  inputs: MinAtar SpaceInvaders (10x10x6 = 600 binary inputs, 6 actions); backup Asterix.
  Cheetah result kept on `main`: score met in all 4 seeds (held-out +1149..+1777), N 33-51, cost 0.42-0.78x.
- **Episode:** the net is regrown from a seed every episode.
  1. Seed: one sensor HN per input channel (600), one motor HN per action (6), ~16 hidden HNs.
  2. Growth phase (not scored): the growing net plays the task; HNs decide with the shared policy;
     N grows by division only.
  3. Scoring phase: net frozen, forward only, task to termination (step cap). Score = task return -
     small fixed cost per axon. Action = argmax of motor HN activity (fixed game rule).
- **HN neuron:** x = tanh(sum w*input + bias) (or the audited variants: norm). Sensors read the screen.
- **Policy:** the shared genome (P ~ 800) as on the cheetah task (morph, birth schedules, bundle WIRE
  with count head, multi-divide). A divided child starts with no axons.
- **Targets:** N >> P (N >~ 10P). Yardstick (CONTROL, FROZEN 2026-12-23): PPO with the MinAtar CNN,
  5M steps, sticky 0.1, 1000-step cap, greedy held-out 16: s0 115.8, s1 110.7 -> Y = 113.25.
  Success threshold 0.785 x Y = 88.9 (cap binds for the CNN in 6-7/16 episodes).
- **Success:** held-out mean scoring return >= 0.785 x yardstick in every seed (0.785 = 1081/1377, the
  old BPTT-hypernet/MLP ratio), with N >> P and learning cost < 0.1x forward, within 24M env steps per
  seed (growth steps counted). N need not grow further once the score is reached.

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
