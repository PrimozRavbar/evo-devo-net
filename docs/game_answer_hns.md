# Game ANSWER HNs (design v1, 2026-12-30; audit pending; USER yes to output HNs 2026-12-30: "evolution must decide this", "must work across many tasks")
No trained readout anywhere. The net itself gives the answer; one global reward (dopamine) comes back. Classes and actions are the same thing
here, so the same game fits speech, bandits, memory tasks and control with discrete actions.
FRAMEWORK: one shared policy (genome), run locally by every HN, ES-trained on the global score only; every change of the net is its decision.
Life: a stream of labelled clips (fit pool only). Forward through the clip from x = 0; at the clip end the net answers; dopamine = reward (1 right,
 0 wrong) - its running mean. The right answer itself is never shown. Then the policy may act. No backward credit, no per-HN payment.
HN: x += leak (tanh(sum w x_src + sum w_u u + b) - x); w, b, leak and links are set only by the policy.
Answer HNs: every HN is either silent or votes for one answer. JOIN (offered answer drawn at random) and LEAVE are policy actions, so evolution
 decides which HNs answer, for what, and how many. Answer = the option with the largest mean end state of its voters + exploration noise (size: gene).
 No price: there is no trained head, so more voters give nothing for free.
Synapse call (a random share f_s of synapses per clip, f_s: gene): sees only w, end state / clip mean / slow mean of source and target, dopamine,
 whether the target voted and whether its option was the answer, synapse age. Two layers with multiplicative units. Output: change of w, CUT.
HN call (share f_h per clip, gene): sees own mean activity, variance, bias, leak, numbers of synapses, voter or not, dopamine, reward level, age, noise.
 Actions: NOOP, DIVIDE, DIE, WIRE, JOIN, LEAVE, SET_BIAS, SET_LEAK. DIVIDE: a new HN beside it with no synapses (no inherited wiring).
 WIRE: one new synapse at w = 0 from an offered source: input channel, near HN or any HN of the net (shares: genes); the synapse calls then grow or
 cut it. No other rule ever changes a weight, bias, leak, link or HN.
Start: 64 HNs without synapses. N has no design cap (memory guard 20,000, reported if hit).
Evolves: policy weights and the game genes f_s, f_h, offer shares, noise, trace speeds, weight scale.
Cost: forward 2 x synapses x steps; learning = every observation op + policy op, counted against development forward; bound 2.0 (hard minimum).
Score: frozen net, no noise, accuracy on fresh clips (ES: validation pool; TEST: test file, 10 other developments).
Tasks in every ES iteration: gsc_g1, gsc_g2 and one task of another family with the same interface (chosen after the speech smoke run). Held out: gsc_g5.
WHY (CONTROLs, runs/outhn/): one global reward teaches answer HNs on random nets 0.61 / 0.58 (hand-written rule, 40000 clips), 0.84 / 0.78 if HN states are
 decorrelated. Chance ~0.14. So growth has a job: make HN states different. The policy gets no hint of this.
BARS (same clips, same N, TEST): (a) tuned random net + the hand-written reward rule; (b) GRU by backprop on the same number of clips and on the same
 ops; (c) the grown net with links redrawn / synapse changes shuffled over synapses; (d) dopamine shuffled over clips (must fall to ~chance).
SMOKE RULE: 2 ES seeds, 30 iterations. PARTIAL = both above start genome by > 0.10 and (d) falls. PASS = both also above (a).
Known risk: ES must find a reward rule from a random policy; if both seeds sit at chance after 30 iterations: FAILED, report.
