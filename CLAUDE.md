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
  Fixed rules are allowed only for the game itself (costs, reward, episode structure).
- HNs are added by division and removed by death (both policy actions). Structure must emerge:
  don't force it (no built-in oscillators, inhibition, wiring templates, inherited wiring).
- No ramping of costs or fees. No rules aimed at an observed failure.
- **N must be much larger than the shared policy** (N >> P).
- Every seed runs to full length and is reported, failures included.
- Controls/baselines may break the framework only if cheap, declared CONTROL before launch, and
  reported only as a control.

## Current game: Genome (branch `shared-genome`)
- **Episode:** the net is regrown from a seed every episode.
  1. Seed: 17 sensor HNs, 6 motor HNs, ~16 hidden HNs.
  2. Growth phase (not scored): the growing net drives the body; each HN decides every K steps
     (staggered) with the shared policy; N grows by division only.
  3. Scoring phase: net frozen, forward only. Score = return - small fixed cost per axon.
  Deciding during the scoring phase is a later variant.
- **HN neuron:** x = tanh(sum w*input + bias), up to ~32 inputs. Sensors read the body, motors drive it.
- **Policy input (~20, local + dopamine):** own state (output stats, bias, age, degree, role), up to 3
  own axons (weight, target activity), neighbourhood (activity, alive, free slot, density),
  dopamine, time in growth.
- **Policy output:** op (EDIT_W, WIRE, CUT, SET_BIAS, DIVIDE, DIE, NOOP) + target + amount.
  A divided child starts with no axons.
- **Targets:** P ~ 2k; N >> P. Yardstick (backprop, already recorded, DESIGN.md): BPTT on the
  hypernet architecture +1081, 64x64 MLP +1377, at 2.4M body steps.
- **Success:** scoring-phase cheetah return >= +1081 in every seed, with N >> P and learning cost
  < 0.1x forward, within 24M body steps per seed (growth steps counted). N need not grow further
  once the score is reached.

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
- `experimenter`: one task per game: build, tests, pre-check/smoke with measured cost. Fixes go to
  the same agent, not a new spawn.
- Main session: orchestrates, does small tasks itself, one game in flight at a time.
- Per game: audit -> build -> pre-check -> screen (2 seeds) -> full run (4 seeds) if it passes.
  Drop after one failed round unless it is a clear bug.
- Stop: success (above); hopeless = 3 batches (9 games) fail with no partial signal; a partial
  signal (some seeds beat the trend, or N grows with return holding) earns one follow-up batch.
