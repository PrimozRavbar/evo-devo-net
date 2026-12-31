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
No separate mutation, no topology search on the hypernet, no crossover.

## Still fixed, and why
- the alphabet: elementary ops, elementary body changes (evolution combines them, it cannot run without an alphabet)
- locality: an HN touches only itself, its synapses, what collect ops bring and global places
- the interface: input values, reward, answer = option with the largest summed vote
- limits: numbers of places, slots, kinds, P-net size (USER: "within limits"); overflow clips; learning <= 1x forward
- no limit on N or synapses except a machine safety stop, reported whenever it is hit

## Score
- Training after development: the SAME method as the GRU control: same optimiser, loss, batches, number of steps, clipping, and the same grid and trials for learning rate and batch. No genes for it.
- Net scored at training steps 0, 5, 15, 50, so short training wins. Learning cost relative to the net's own forward pass is subtracted. Size itself is not charged.
- Reported next to it: a GRU with the same steps, and a GRU with the same total compute. A win needs both, on TEST, clean held-out tasks included, ES cost shown.
- Score at step 0 reported separately. P = numbers in use (slots and hidden units that are on). N/P reported.

## Start
STEP starts as weighted sum -> tanh -> output, one action kind each that wires / divides / votes; everything else random and mostly off. No learning rule is given.

## Open risks
1. About 1,500-2,500 numbers under ES with 12 pairs: slow. Needs more pairs or more starts.
2. Random programs mostly do nothing. First cheap check: share of random genomes that beat a guess on the easy pattern tasks, against version 7 starts.
3. Dividing without use is free if size is not charged: watch whether removing HNs lowers the score (declared CONTROL).
