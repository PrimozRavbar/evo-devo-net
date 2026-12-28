# Games batch "variety" (researcher, 2026-12-28; design only, not audited, not built)

## 1. Does the hypothesis "same decision everywhere -> no variety -> below random" hold?
Measured on the ES_gsc_long_s2 genome, one process, no training. VALIDATION only, TEST not read. All altered nets are CONTROL.
One genome, 2 developments, 1 random draw per arm: a description, no significance.
Scripts (temporary): /tmp/claude-0/s/096983702403/scratchpad/var.py, fit.py, sgn.py.

**Half 1, "the policy decides the same almost everywhere": YES.**
- The observations do differ. Across recurrent candidates the 3 correlations have sd ~0.42 each (range -1..1), fan-out 0.12.
  Between HNs: mean 0.32, sd 0.16, lag-1 0.28, input corr 0.29, density 0.26, leak 0.30, bias 0.49, sum|w_u| 0.45.
  That is large enough for a tanh layer of 8. A candidate's current weight is always 0 (no information).
- The evolved policy hardly uses them. Share of output variance that lies WITHIN one call (= due to the candidate's own
  features, because the HN part is constant in a call):
  | output | mean | sd | share within a call | share < 0 |
  |---|---|---|---|---|
  | recurrent accept logit | -1.16 | 0.44 | 0.17 | 1.00 |
  | recurrent initial weight | +0.39 | 0.07 | 0.22 | 0.00 |
  | input accept logit | +0.33 | 0.14 | 0.00 | 0.01 |
  | input initial weight | +0.24 | 0.02 | 0.01 | 0.00 |
  | held synapse: weight change | +0.18 | 0.33 | 0.37 | 0.33 |
  | held synapse: cut logit | +0.14 | 0.35 | 0.43 | 0.36 |
  (Held rows mix input and recurrent synapses and include the current weight, so their share is an upper bound.)
- Replacing every synapse feature by its mean during development: val 0.420 / 0.439 against 0.434 / 0.430 (fit 2000). No loss.
- Bias and leak are written from ONE shared "amount" output. Its logit is -3.2 (sd 0.4), so tanh gives -1 every time: bias -1,
  leak at the floor. 4 of 8 hidden units are saturated (|h| > 0.95) in 40-66% of calls.
- Easy ES optimum? Plausible: one output bias shifts all weights at once and shows in every score, while using a feature needs
  several weights to line up. Not proven.

**Half 2, "that is why it is below random": NOT SUPPORTED.**
Validation accuracy (2000 clips) against the number of clips the ridge readout is fitted on, developments 0 / 1:
| net | fit 600 (= ES fitness) | fit 2000 | fit 8000 |
|---|---|---|---|
| grown | 0.322 / 0.328 | 0.451 / 0.450 | 0.530 / 0.539 |
| sparse random, same counts, best of 3 settings | 0.257 / 0.269 | 0.418 / 0.409 | 0.553 / 0.558 |
| grown, bias U(-0.2, 0.2) | 0.217 / 0.239 | 0.331 / 0.349 | 0.447 / 0.477 |
| grown, input signs random | 0.230 / 0.231 | 0.332 / 0.337 | 0.444 / 0.442 |
| grown, one leak 0.2 | 0.316 / 0.316 | 0.449 / 0.433 | 0.538 / 0.531 |
| grown, recurrent signs random (fit.py) | 0.320 / 0.338 | 0.467 / 0.472 | 0.580 / 0.586 |
| same, other draw (sgn.py) | 0.331 / 0.330 | - | 0.563 / 0.590 |
| grown, ALL recurrent weights negative | 0.308 / 0.301 | - | 0.580 / 0.582 |
| grown, recurrent weights scaled to radius 0.8 | 0.314 / 0.307 | - | 0.534 / 0.539 |
| grown, no recurrence | 0.239 / 0.246 | - | 0.383 / 0.396 |
1. The grown net BEATS the sparse random net at the fit size ES scores (600) and at 2000. It loses only with a large fit
   (8000 here; TEST uses 20000). ES optimised what it was given; the ranking flips between fitness and TEST.
2. The sameness of bias and input signs HELPS: randomising either costs 0.06-0.10 at fit 8000.
3. The recurrent sign matters, not its variety: all-negative (no variety) gains as much (+0.04 to +0.05) as mixed signs. At fit 600
   the all-negative net is slightly worse (-0.014 / -0.027), so today's ES would not select it.
4. Effective dimension of the features: grown 2.3, sparse random 2.5-2.8, all-negative 2.7-2.8. Small differences.

**Do first (not a game): make the ES fitness use a readout fit close to TEST.** --sq-fit 8000: scoring one net took 4.6 s against
1.2 s; I estimate an ES run 2-3x longer. It changes no rule between HNs, but it follows an observation, so the auditor must rule. REFS
and the 600/300 assert must be redone. Without it every game below is selected on the wrong quantity on GSC.
Cheapest test: re-score saved parents of ES_gsc_long_s2 / s3 at fit 600 and 8000; if their order agrees (Spearman >= 0.8), the
mismatch does not steer selection within a run and this step is unnecessary.
Limit: with a ridge readout on all HNs, swapping partners never cost anything so far (SCORE_gsc.log). GSC can show a better net, hardly
"the right partners"; the closed-loop task must show that.

## 2. The games (all on top of TRY-AND-KEEP; decisions stay per synapse)
Cost base, measured at N 256: learn/fwd_dev 1.46 = candidates 0.79 + held synapses 0.44 + HN part 0.23. Forward is only ~17 flops per
HN per step (E/N ~3.4), so the ratio is flat in N: both sides grow with N. It falls only if calls per HN get rarer or fan-in grows.

### Game 1: LOOK AGAIN LATER (rank 1)
Rules: a) each held synapse has one number m in [-1, 1], 0 at birth, written only by the synapse head when it looks at that synapse,
and shown to it next time. b) The same head chooses when that synapse is looked at next: 1, 2, 4 ... 64 calls. c) The HN head
chooses in the same way when the HN draws candidates again. Unlooked synapses are unchanged. Declared start: interval 4.
Why: a decision can build on earlier looks (try, confirm, settle), so two synapses with different histories can end up different,
and a longer wait gives fresh evidence (the 32-pair window spans ~4 calls, so looks closer than that share data). Biology: silent -> stable synapses, synaptic tagging.
New against earlier: SLEEP (cheetah) and GATE were per HN and without memory; both let the HN skip, neither gave the synapse a state.
Cost estimate: 0.23 + (0.79 + 0.44) / 4 = ~0.54 at interval 4; ~0.31 at 16. It falls with N only because T_d grows with N (4000 ->
16000) and intervals can grow with age. Bookkeeping (a counter per synapse) must be charged.
Main risk: ES gets no reward for being cheap, so intervals may drift back to 1 (cost 1.5+). Report the intervals.
Auditor: is m "per-HN statistics as a learning signal"? I say no: it holds no reward and no credit, only the policy's own note.

### Game 2: REFERRALS (rank 2)
Rules: of the 8 candidates, up to 5 are drawn from the sources of the HN's own current sources (one hop along existing wires; input
channels those sources read count as input candidates only if they are in the HN's own mask); the other 3 as today. Too few
sources: random draws as today. The policy sees the same 6 features and accepts / refuses as today.
Why: what an HN is offered then depends on what it already chose, so early local choices open different pools and HNs can drift
apart. In a closed loop a motor HN can work its way upstream towards the sensors. Biology: axons following earlier axons.
New: no earlier game took candidates from the net itself (WIRE / SEL-STAB / OFFER: position or distance only).
Cost estimate: ~1.35 (fewer rejected draws); ~0.5 with Game 1.
Main risk: BORDERLINE. It favours triangles, which can be read as a wiring template; the auditor must rule. It can also lock HNs into
cliques (hence 3 random draws). It must not be sold as a fix for the missing sensor -> motor paths.

### Game 3: MARKS + NEIGHBOUR SIGNAL (rank 3)
Rules: each HN carries 2 numbers in [-1, 1], 0 at birth, not inherited, written only by its own policy call. The synapse and offer
heads see the source's marks. New here: the HN head also sees the mean marks of the candidates it was just offered and of its sources.
Why: today an HN sees nothing its neighbours decided. With this signal the policy CAN make unlike or like neighbours; nothing says
which. Biology: Delta-Notch signalling turns equal cells into different ones.
New against earlier: MARKS (fallback, passed with conditions, not built) had no neighbour signal to the HN. TYPE-WIRE
(dev_genome_study, no build found) inherited the marks and used a box mean.
Cost estimate: +0.07 -> ~1.55 alone; ~0.6 with Game 1.
Main risk: marks collapse to one value, like bias and leak did. Auditor: it must not become a genome-chosen connection rule.
BORDERLINE in motive: it is the game closest to "adding variety", and section 1 says variety is not what is missing on GSC.

## 3. Pre-check, same for all three (informs, never gates)
GSC, validation only, 1 core. Estimated ~7 min per arm of 64 at ~6 s per net; not measured with the new code.
1. Start: the ES_gsc_long_s2 genome; new parameters at their declared start.
2. Arm A: 64 random draws of the NEW parameters. Arm B: 64 random draws of the same size on the OLD parameters, old game. Arm C: as A,
   but what the new rule adds is scrambled (Game 1: m and intervals permuted among the HN's synapses; Game 2: the 5 referred
   candidates replaced by other HNs' referrals; Game 3: marks permuted among HNs).
3. Pick the best of each arm at fit 8000 on development seed 0, score it on 4 fresh developments and other validation clips.
4. Signal = A above B by >= 0.02 AND above C by >= 0.02 AND above the sparse random net with A's own counts
   (scripts/sparse_random_control.py, best of 3 settings by validation). Between-development sd is 0.015-0.024, so with 4 developments
   per arm 0.02 is only ~1.2-1.9 standard errors of a difference (unpaired); use the same seeds in all arms, treat a pass as a hint. Report learn/fwd_dev and the within-call share of section 1.
   "Not above C" = the new information is not used: the falsifier.
Closed-loop check (Waterworld; same arms, 16 draws): report return, return with the input zeroed, and the blind floor (~+85). Signal =
grown minus zeroed input >= 15 on 20 fresh developments. Estimated hours, not minutes; only after the GSC part.
Cheetah: the best-of-64 part would have passed at init scale 3 (6 of 64 random genomes > +50, best +583) and REJECTED it at scale 1
(0 of 64). Those draws came from the build with broken I/O. The scrambled arm and the sparse random net were never measured there,
so that part is uncalibrated.

## 4. Order
Fitness fit size -> Game 1 -> Game 2 on top of 1 -> Game 3 on top of 1. Literature (search snippets only, papers not opened):
heterogeneous time constants help trained spiking nets (Perez-Nieves 2021) and reservoirs (Tanaka 2021); Notch-Delta symmetry breaking
(PMC5134009 and others); anti-Hebbian recurrence decorrelates reservoir states (arXiv 2101.05848). No source shows that any of these
three rules beats a random reservoir.
