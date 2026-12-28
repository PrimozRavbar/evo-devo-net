# Game TRY-AND-KEEP (design, 2026-12-28; not built, not run)
Why: in every run so far random rewiring leaves the score unchanged (docs/brief.md tail). WIRE picks its source at random;
synapse correlations are measured over only 6-16 steps; the ridge readout can use almost any random net.
Task: MinAtar Breakout, closed loop, no trained head. Motor HNs are fixed output cells (existing I/O layout rule).
Rules (changes to the existing OFFER game):
1. Full policy call: the HN is shown 8 random candidate sources (existing OFFER draw). The shared policy accepts or
   refuses each and sets the initial weight. On later calls it keeps / edits / cuts each synapse (existing syn head).
2. Seen per candidate and per existing synapse, all local: corr(pre, post), lagged corr(pre(t-1), post(t)),
   corr(pre, the HN's own summed drive), source fan-out, current weight (0 for a candidate).
3. Activity history: 64 samples, 8 steps apart (512 steps), instead of 6-16 consecutive steps. K 400, T_d 8000, N <= 256.
4. The game gene is OFF: game settings and neuron model fixed. ES trains the shared policy only.
Variants, each only if the auditor allows it: (1b) add mean of pre * post * the global dopamine that followed, as an
observation; (2) MARKS: 2 numbers per HN, written only by its own policy call, 0 at birth, visible to choosers.
Cost (estimate, to be measured): learn/fwd_dev ~0.26, all observation flops counted.
PRE-CHECK, fixed before building (1 core, <= 15 min): 24 random policies (12 at init scale 1, 12 at scale 3), N 256,
T_d 4000, 10 episodes each; the best is re-scored on 60 fresh episodes against 3 rewire twins, 3 statistics twins and
zeroed input. PASS = grown >= 1.5 AND >= 2x the best twin mean AND zeroed input <= 0.7. References: best blind constant
action 0.545, random net + trained head 5.37, CNN 8.76. It informs the next step; it does not gate the task.
