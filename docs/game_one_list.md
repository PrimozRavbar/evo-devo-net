# Version 9: ONE LEARNING LIST (design, 2027-01-01). Changes to docs/game_rules_as_programs.md only; everything not named here stays as it is.

Why: in version 8 a learning rule is possible (CONTROL hand3.log: iris .72, cancer .92 before any backprop) but needs the right order of four program blocks plus ~6 matching lines. Evolution cannot climb to that.

(After the design audit of 2027-01-01: general product instead of a receiver x sender x global one, position of P-nets and actions evolves, sieve per seed, checks are diagnosis, not gates.)

1. **One list instead of REWARD / HN / SYN and the order gene.** LEARN: 48 lines, run top to bottom once per learning step. Each line holds choices: who runs it (off / whole net / every HN / called synapses), op, place written, places read, 2 numbers.
   What a line wrote can be read by every later line of the same step. `in`, `out`, `near`, `all` stay available to HN lines (so a backward signal can still be found, none is built in).
   Two more kinds of line: "synapse P-net" (adds to places, may cut) and "HN P-net + its action". Their positions in the list evolve like those of any line. STEP is unchanged.
2. **One table of readable places, the same for every line:** own places, places of the receiving HN, places of the sender, global places, the constant 1. HN lines: receiver = sender = itself. Net lines: only global places.
   It replaces read_s / read_t / glob. All ops read from this table.
3. **One more general op, `prod`:** place written += c1 x A x B x C; A, B, C each drawn from the whole table, no preference, same op for every kind of line. Cost: its real ops. How often random lists contain reward x receiver x sender is logged. CONTROL: the same search without `prod`.
   Codes of the options are spread evenly on the sphere (fixed once, blind to what an option does), so every kind of line and every place is about equally likely. Among the ops a line may use they are less even by chance: `prod` 1.4x in synapse and net lines, `out` 1.2x in HN lines.
4. **Cost follows what is on.** A synapse is charged for the lines and P-net units that are on.
5. **ES.** Changes of numbers as in V8b, sigma evolves, floor 0.005. New: in half of the pairs also m choices get a change as long as the choice vector itself (sd 0.35). These are mutations of choices, scored like every other change; m = 1 + Poisson(rate), the rate evolves in 0.5-40 (start 6; most moves hit lines that are off: 10 moves change ~1 line).
   In V8b sigma fell to 0.003 and no rule flipped any more; the rate may sink to its floor in the same way, so it is logged every round. Third new genome: softmax of the returns over the best quarter; the best one has about half of the weight. The mean is stretched so that the best one's change counts in full (half a move of a choice does not flip it): half of this genome's weight is one change, the rest is added in proportion to the returns.
   Parent stays unless beaten twice, as in V8b.
6. **Start.** Half with the declared start programs (STEP, action kinds), NO learning rule. Plus a sieve: 200,000 random LEARN lists per seed (fixed 2027-01-01 09:05 UTC for both seeds, before any result was logged; first planned 1.5M; the run starts even if a seed has no survivors), drawn blind (call chances tgt_b, src_b too, ~ N(0, 2)), a separate sieve for each seed, validation clips only, no held-out tasks: iris -> iris, cancer, digits -> full score.
   Survivors (the first 32 of the seed's own sieve) enter the normal start selection on fresh lives. All its ops count in the ES cost, those of earlier runs too if their genomes are reused.

Diagnosis, never a gate (USER: pre-checks never gate a task):
 A. The hand-written rule (CONTROL only; never a start, never used to tune the sieve or the alphabet) in the new list scores like in version 8 (hand3.log, true and wrong reward).
 B. Sieve: does a random list beat its own wrong-reward CONTROL on 12 new lives, with the bar corrected for the number of lists retested?
 C. From the hand rule: 200 one-choice and 200 number changes: how many keep half of the gain?
For any result: wrong-reward and shuffled CONTROLs, step 0 separately, GRU at equal steps and equal compute, clean held-out TEST, N, P, N/P, ES cost.
Later, not in this version: development longer than 640 clips.

## Change during the run, both seeds (2027-01-01, seed 0 after 2-3 rounds, seed 1 after 4-5)
- Training stop has its own limit, 2e11 ops per life (was 4e10, which gave a 70,000 HN net on mnist 3 of 50 steps; runs/search/v9_train_limit.log). Development stop unchanged (2e10). Set once.
- Scores after 0, 5 and 15 training steps (was 0, 5, 15, 50), so that fewer big nets are cut: 15 steps fit for up to about 85,000 HNs on mnist (seed 1 has already logged N 92,272, so some are still cut). Decided after the scores in that log were visible; step 0 now weighs 1/3 instead of 1/4. Last scoring change of these runs; another one means a fresh start. The 50 and 500 step points stay in the final comparison with the GRU.
- Rounds before and after are not comparable; the start genomes were chosen under the old stop, which disfavoured huge N; ES cost = partial estimate. Faster engine, same developments bit for bit (scripts/same_engine.py).

## Reach: how local or global HNs interact evolves (USER 2027-01-02: "should also be evolved. Only the cost matters")
Before: the mix input / near / any HN / a source of its sources evolved per action kind, but `near` was one number for all (still 8 in both seeds) and plain numbers hardly moved (sigma ~.007).
Now, all evolved, no preference for local or global, only counted ops:
- each action kind has its own short distance n, and a stretch x = a + b * (a place of the HN, which the HN P-net can write), cut to 0..1. It looks up to n^(1-x) * (N/2)^x places away: x = 1 is the whole net;
- shape p of the distances (d = reach * u^p): even, or mostly close and a few far; number of hops (1 to 16) of "a source of its sources" (was 2);
- a `near` line of STEP or LEARN: its first constant is x, so a signal goes from the next HNs to the whole net;
- cost: +12 ops per partner looked up this way, 32 per hop as before.
- ES: every fourth change also moves 1 + Poisson(rate_n) plain numbers of the game (log / logit scale) by sd .5; rate_n evolves (.5 to 40, start 6). Every second change moves choices as before, every fourth stays pure sigma.
Older genomes get zeros there, which is the old rule (bit-identical nets while the 12 ops are left out).

## Cost of a net (USER 2027-01-02: "There should be cost to that", on the huge, slow nets)
Was: learning / own forward + development / own training, so size was free. Added to those two (USER: "Add it to the other costs"): log10 of all ops of the net (development + its learning + training to the last point) in units of a GRU-16 trained as long.
Weight unchanged (.1 per factor 10; N/P .05, now also per factor 10 instead of per doubling, so that growth alone never pays: cost comes before N/P), same on every task, never ramped. The learning bound (<= 1x forward) stays. Score still counts most.

## g-costs and p-costs (USER 2027-01-02: g-costs "fully evolve, e.g. cost per distance of a connection"; p-costs "which we set, e.g. cost of compute, beating backpropagation". "P-costs determine fitness. G-costs are evolved rules of games.")
**g-costs** (GCOST, genome.PRICES): every HN has a purse, one of its places (which one evolves), so the shared policy and the LEARN lines can read and write it. 18 evolved numbers, any sign, all 0 (free) at first:
a new synapse from an input / an HN; over distance (price and shape); keeping a synapse, by distance, keeping an HN; a division, what the parent hands to a child; a call of the HN P-net; the size of the own output;
a signal (in / out / near / all line), by its reach; a cut; income per learning step, per reward, per own right vote; how deep debt may go (starts at 5). What has a price happens only if the HN can pay. Running costs may
push an HN into debt; debt never kills or cuts: only the policy does. Values within .1 of 0 count as 0. Once anything has a price the purse is not reset between clips. Ops of the accounting count as learning cost.
g-costs never enter the fitness.
**p-costs** (es.py, ours, the same on every task, never ramped): learning / own forward; development / own training; total compute (log10, GRU-16 units): .1 together per unit; N/P .05 per factor 10;
new: falling short of a GRU given the same total compute, .25 per spread (score itself: 1 per spread). Bar: gru_bar.json, CONTROL by scripts/gru_bar.py, validation, best of 2 sizes x 3 learning rates, scored on fresh seeds.
**Also:** development length is no longer cut at 640 clips / 6,400 steps (the compute cost and the safety stop --max-ops remain). P-nets (USER: "Sizes of p-nets can increase if Ns are large. The ratio matters"): up to 128 hidden
units (was 32), and the switches of the units mutate like plain numbers (both seeds still had the 4 they started with).
Old genomes grow bit-identical nets while the 640 cut is kept in; without it both seeds develop over 735 clips at once.

## Space (USER 2027-01-02: "HNs should be able to move around a large grid during dev. The movement of course is produced by the policy. The rules of the movements and consequences e.g. do axons get longer/shorter as they move in relation to other HNs should evolve.")
Every HN and input has a cell on a grid (side evolves, starts at 1024). The policy never sees a coordinate, only local things. Birth order no longer means anything: `near`, reach, and every distance price use the grid.
Inputs sit on a ring (its radius evolves), the first HNs in a disc, a child a small (evolved) distance from its parent.
- **Move** = part of an action, so the HN P-net decides it: a share of the way to the mean of its senders / receivers / neighbours (< 0: away), a random step, its last move again; all x (1 + a + b x a place of the HN).
  One set of numbers per action kind. Starts at 0 (nobody moves).
- **Consequences, evolved:** how much of a change of distance an axon's length follows (0: keeps its length, 1: follows); how far senders / receivers are dragged along; whether the length is written into a synapse place,
  where any LEARN line, the synapse P-net, a cut rule or STEP can use it; what HNs feel (crowding, mean length in / out, own last move), each with its own switch; g-costs `move` and `stretch`, next to the distance prices.
- **Cost:** everything counted: 20 per HN for the squares per action line, 3 per synapse when senders / receivers are looked up, 40 per point tried for a near partner, 14+ per synapse when lengths are used and have changed.
Plain numbers of every block are now equally likely to mutate, whatever the size of the block. Pictures of evolved nets only: scripts/draw_net.py, docs/img.
