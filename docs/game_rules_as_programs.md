# Game RULES AS PROGRAMS (version 8), DESIGN, not built yet

USER 2026-12-31: "all game rules must evolve! HNs observations, new actions, message types, new forms, all evolve. Training method should be
comparable to the backprop control. P-net size could evolve within limits." Version 7 only tuned numbers inside rules written by hand.

**Idea.** No rule is written by us. The genome holds small programs; the programs are the rules. One genome, one real vector, trained by ES only.
Every HN runs the same programs on what it holds itself, so they are the shared policy together with the P-net.

## What an HN, a synapse and the whole net hold
Numbered memory places without a given meaning: HN up to 16, synapse up to 6, global up to 12. Only these have a fixed role, because the task or the body needs them:
HN 0 = output sent to others; HN 1 = vote strength; HN 2 = option voted for; synapse 0 = weight; global 0..3 = 1, reward, end of episode, value of the answer given.

## Instructions
`place = op(place, place, c1, c2)`. Ops: off, copy, add, subtract, multiply, safe divide, min, max, abs, tanh, clip to 0..1, sine, exp, log, step (a > b), leaky mix, normal noise, constant.
HN programs also have collect ops (this is how HNs talk):
- in: sum over own incoming synapses of synapse place x sender's place
- out: sum over own outgoing synapses of synapse place x receiver's place (a backward signal can be found, is never built in)
- near / all: mean of a place over HNs born near in time / over all HNs; global: read a global place
Number of message kinds = number of collect instructions switched on; what is said = whatever place is read.

## Programs (slots, each can be off)
| Program | Runs | Slots | Replaces the fixed |
|---|---|---|---|
| STEP | each HN, each net step | 10 | HN model (tanh, spiking, adaptation, leak) |
| REWARD | once per learning step | 16 | dopamine logic; may read means over HNs |
| HN | each HN, each learning step | 24 | observations, messages, local dopamine, gate |
| SYNAPSE | each called synapse | 12 | synapse observations, traces, weight limits, competition |

**P-net.** Two small nets (HN and synapse). Which places they read, how many (up to 16) and the hidden size (0 to 32) evolve. Their outputs go to memory places and action drives.

## Actions
Up to 16 action kinds. A kind is a row in the genome, not a name: how strongly it does each elementary change: make HNs (number, which places the child copies),
remove itself, add synapses (number; source from inputs / near / all / sources of own sources; start weight), remove own synapses (which place decides), write a place.
A new action = a new mix of elementary changes. The P-net picks the kind per HN; synapse edits are decided per synapse by the synapse program and P-net.

## Choices inside ES
Every choice (op, place, on/off) is read from a few real numbers: each option has a fixed random 3-number code, the nearest code wins. ES perturbs the numbers, so choices flip.
No topology search on the hypernet, no crossover. ES is the only thing that changes the genome (next section).

## The ES (V8b, 2026-12-31)
- 12 antithetic pairs around one parent genome; every HN of a net runs the same changed genome; 10 of 28 tasks, 2 lives each. Fitness: ranks per task (score, small cost and N/P terms).
- A change is Gaussian noise on all numbers, on a random 1/10 or on a random 1/50 of them (same length). Size = sigma x a random factor. sigma evolves towards the sizes used by the best quarter (start 0.012, kept in 0.002-0.05).
- New genomes, all weighted by the returns: (1) sum of the changes weighted by the return differences of the pairs, (2) 3 x that step, (3) mean of the best quarter's changes, weighted by how far their returns are above the rest.
- The parent stays unless the best new genome beats it on fresh lives of all 28 tasks by more than one standard error over tasks, and again on other new lives (gain above 0, pooled gain above its error).
- Start: 64 random genomes; the best 4 are looked at again on fresh lives. Every 10 rounds: parent vs START on fresh lives, logged only.
- Selection uses validation clips only; the same ones serve all rounds, so only TEST counts for claims. Counted in the ES cost: everything above.

## Also in the genome (was missing in the first draft)
Start N, clips / steps of development, net steps per input, which HNs and synapses are called (a value the programs write, read as a chance), how a kind is picked
(sampled or largest), P-net curve (from the same ops), order of the four programs inside a learning step, which places are cleared between clips or episodes (one choice per place),
writer of global places 4-11 (the REWARD program), how votes add up (sum divided by voters^power, as version 7), number -> option (round and wrap, or largest of several places).

## Cost: one reference, nothing can hide
R = 2 E' + 7 N' ops per net step, counted only over HNs and synapses on a path from an input to a voter. ALL other ops, wherever they run (STEP extras, collect ops, REWARD, idle HNs,
P-nets, edits, wiring), are learning cost. Learning <= 1x R during development, hard. Goal < 0.1x. A richer HN model is therefore possible but paid for.

**After the second audit (PASS to build, these are part of the design):**
1. An unwired start has R = 0 and could never wire. A one-off credit of 32 clips of a GRU-16 forward pass (32 x 20 steps for agents) may be spent first; it must be paid back: learning / R <= 1 over the whole
   development, otherwise the net scores a guess and is logged as over bound.
2. R skips synapses of weight 0 and paths longer than the net steps available. The cost and N/P terms of the score use an effective number of HNs, (sum c)^2 / sum c^2 with
   c = |spread of an HN's output x its effect on the answer| on validation clips after training. Scoring only, the net never sees it.
3. Cost and N/P count on a task only for genomes above a guess there; task weights come from the score alone.
4. Training and test start every clip (every test life for agents) from the state saved at the end of development.
Safety stop: 2e11 ops per life. The control "idle HNs removed" also removes the HNs with the lowest c.

## Still fixed, and why
- the alphabet: elementary ops, elementary body changes (evolution combines them, it cannot run without an alphabet)
- locality: an HN touches only itself, its synapses, what collect ops bring and global places. No program can read an index, a position or an ID.
- the interface: input values, reward, answer = option with the largest vote. Reward is off for clips at test and in training after development.
- limits: numbers of places, slots, kinds, P-net size (USER: "within limits"); overflow clips; learning <= 1x R
- copying synapses to a child is not in the alphabet (inherited wiring is forbidden). Copying HN places is, off at the start.
- no limit on N or synapses except the machine safety stop: a life ends when its ops pass a limit, and the net is scored as it is then; every hit is counted in the log.
  Estimate: N 15,000 with 10 synapses each, 16 steps per clip, 50 training batches of 32 clips: 2.5e10 ops, about 0.5 min per life; memory is no problem. To be measured on the real engine.

## Score (fitness), in the order of CLAUDE.md
Per task, ranks among the genomes of this iteration, weights fixed before launch: score 1, cost 0.1, N/P 0.05.
- score: mean accuracy / return after 0, 5, 15, 50 training steps
- cost: learning cost / R, plus development ops / ops of the 50 training batches
- N/P: only HNs on a path from an input to a voter count (N'), so idle HNs bring nothing and cost ops
Every genome gets the same largest development allowance: 640 clips (20 batches), or 6,400 steps for an agent. Using less lowers cost.
USER order "score, then cost, then N/P" is the reason for the last two terms; it rewards the goal, not a way to reach it.

## Training after development = the control's method
Same for the grown net and the GRU: backprop through time, Adam, clip 1, same loss, batches and steps. Trained: weights and the constants / HN places STEP reads (the GRU also trains everything).
Gradient of step (a > b): the usual smooth stand-in; min / max: the larger side; noise: none; fixed for all genomes.
Inside the ES one shared learning rate and batch for all genomes (no gene). Final results: same grid, same number of trials, chosen on validation, reported on TEST.

## Comparison, both directions
GRU size, learning rate and batch tuned on validation, sizes up to our ops per batch. Points 0, 5, 15, 50 and 500 steps. Two bars: same steps, same total compute (development included).
Where our agent sees the reward as input at test, the GRU does too. A win needs both bars, TEST, clean held-out tasks included, ES cost shown. Step 0 reported separately.
P in use and full genome length both reported with N, N', N/P.

## Controls (declared, final genomes only)
wrong dopamine; shuffled wiring; idle HNs removed (score must stay the same, shows N' is honest).

## Start
Half of the start genomes: STEP = weighted sum -> tanh -> output, and simple kinds that wire / divide / vote, rest random and mostly off. Other half: everything random. All of it can evolve away.
No learning rule is given.

## Open risks
1. 1,500-2,500 numbers under ES with 12 pairs: slow. N >> P then needs N' far above 15,000.
2. Random programs mostly do nothing. First cheap check (does not gate the design): share of random genomes above a guess on the pattern tasks, next to version 7 starts.
3. Choices may flip too rarely or too often under sigma: flips per iteration are logged. (V8 at sigma 0.05: 23 of 24 changes made the genome worse, runs/rules/V8_sens.txt.)

## Built 2026-12-31: evo_devo_net/rules/ (genome.py, engine.py, train.py, es.py), tests/test_rules.py (27 pass)
Differences from the page above: genome length 3,538, P in use about 1,200 at the start. Extra op `copy`. `sum` ops bring their value unscaled.
- An action, child or new synapse that the learning allowance cannot pay for does not happen (from a random HN on). This also stops runaway growth inside one step.
- A net over the bound (learning / R > 1.01) scores below every net within it, worse the further it is over; in TEST it scores a guess (1 / options; worst return for agents).
- Option voted for = place 2 rounded down, wrapped at the number of options, < 0 none (fixed interface, not a choice of the genome). HN place 3 (read only): was my option answered.
- Start credit: 32 clips / 640 agent steps of a GRU-16 forward pass, fading to 0 at half of the development.
- Vote gain at the start of training 5, exploration in training 0.1, learning rate 0.01, batch 32: same for all genomes. Slope of `step`: smooth stand-in.
- In the ES only: a net whose answer depends on no HN's output is scored once, untrained; logged as `dead`.
- Safety stop 2e10 ops per life.
- Choice numbers are rescaled to length 0.35 after every ES update (only their direction matters), so new instructions can always still switch on.
- Kinds: writing a place can be off; it writes value + spread x noise, all in the genome.
- Fixed with reasons: HN place 3 (its option was answered or not: local outcome, part of the interface, may be ignored); start credit (an empty net has no forward pass to pay from);
  4 P-net outputs, 4 curves, 4 source types (alphabet and limits; kinds and programs combine them).
- 2026-12-31 first launch crashed (out of memory: a random start genome grew 311,096 HNs, 1.6 million synapses). Now: a training batch goes through in pieces (same gradient, tested against the GRU control's trainer);
  safety stops, counted in the log as `stopped`: 4 million HNs, 8 million synapses, training ops 4e10 per life (later points keep the last score), agents whose batch does not fit in memory are scored untrained.
- What the training stop means (auditor's arithmetic, 10 synapses per HN): the 50 training steps are cut short above about 11,000 HNs on mnist, 31,000 on iris, 39,000 on digits, 30,000 for agents. Not a cap on N,
  but a real limit of this machine. Nets with more than 1 million synapses are trained one at a time (file lock).
