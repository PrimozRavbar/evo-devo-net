# Version 9: ONE LEARNING LIST (design, 2027-01-01). Changes to docs/game_rules_as_programs.md only; everything not named here stays as it is.

Why: in version 8 a learning rule is possible (CONTROL hand3.log: iris .72, cancer .92 before any backprop) but needs the right order of four program blocks plus ~6 matching lines. Evolution cannot climb to that.

1. **One list instead of REWARD / HN / SYN and the order gene.** LEARN: 40 lines, run top to bottom once per learning step. Each line holds choices: who runs it (off / whole net / every HN / called synapses), op, place written, places read, 2 numbers.
   What a line wrote can be read by every later line of the same step. HN lines may also read global places, synapse lines also the receiving HN, the sender and global places, in place of the old read_s / read_t / glob ops.
   After the list: synapse P-net (adds to places, may cut), then the HN P-net and its action kind, as now. STEP is unchanged.
2. **One new op for synapse lines, `prod`:** place written += c1 x (a global place) x (a place of the receiving HN) x (a place of the sender). All three places are evolved choices; global place 0 is the constant 1.
   For HN lines: place written += c1 x (global place) x (own place) x (own place). Cost: its real ops (6 per call) plus reading the synapse, charged to learning. The reward is one of 12 global places; nothing points the op to it.
   No backward path is built in: a value of the sender / receiver is what these HNs hold themselves.
3. **Cost follows the lines that are on.** A synapse is charged for the lines and the P-net units that are on, a P-net with no unit and no output on costs nothing and does nothing.
4. **ES.** Changes of numbers as in V8b, sigma evolves, floor 0.005. New: in half of the pairs also m choices get a change as long as the choice vector itself (sd 0.35), so that rules keep flipping; m = 1 + Poisson(rate), the rate evolves in 0.5-10 (start 2).
   Why: in V8b sigma fell to 0.003 and no rule flipped any more. Weights of the third new genome: softmax of the returns over the best quarter, sharp enough that the best has about half of the weight (averages of flipped choices do not flip).
   Parent stays unless beaten twice, as in V8b.
5. **Start genomes.** As before (half with the declared start programs for STEP and action kinds, NO learning rule), plus a sieve: 20,000 random LEARN lists on the best start genomes, scored untrained on small tasks (scripts/rule_search.py way: iris -> iris, cancer, digits -> all tasks with the full score).
   The sieve only proposes start genomes; they enter the normal start selection. Its ops are counted in the ES cost.

Falsifying pre-checks, before any run:
 A. The hand-written rule (CONTROL) written in the new list scores like hand3.log (iris >= .65, cancer >= .85, true above wrong reward).
 B. Sieve: does any random list beat its own wrong-reward CONTROL by 3 standard errors on iris and cancer over 12 new lives? If none of 20,000: the list is not enough, no launch.
 C. From the hand rule (CONTROL): 200 one-choice and 200 number changes; if fewer than 10% keep half of the gain there is no path to climb.
Later, not in this version: development longer than 640 clips.
