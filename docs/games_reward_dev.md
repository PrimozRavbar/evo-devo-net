# Batch: a goal signal during development (researcher, 2026-12-30)

**Verdict first.** I do not expect any of these to beat tuned random nets because of the dopamine. With a full trained readout at
N >= 1000, the readout already finds the goal in random features; what the net can still add is variety, which needs no goal.
In small probes a goal signal added about nothing, but a goal-free local signal (HNs unlike their neighbours) added +0.03 to +0.04.

## Probes (scripted stand-ins, CONTROL, no policy, no ES; 1 core, seconds to 3 min each)
Speech: 2400 fit / 1200 held-out clips drawn from the group's fit pool, HN settings of the tuned random net, accuracy. Not TEST.
A. Keep n of 6000 random HNs (6 nets of 1000; dropped HNs still run and feed the others, so this flatters every rule):

| kept by | g1 n 250 | g1 n 1000 | g2 n 250 | g2 n 1000 |
|---|---|---|---|---|
| random (mean of 4) | 0.77 | 0.83 | 0.71 | 0.79 |
| corr with reward, 160 clips | 0.781 | 0.830 | 0.760 | 0.819 |
| the same, 1600 clips | 0.764 | 0.822 | 0.718 | 0.791 |
| full ridge weights (not local; reference) | 0.846 | 0.873 | 0.812 | 0.850 |
| the same, labels shuffled | 0.823 | 0.869 | 0.776 | 0.838 |
| unlike 32 HNs nearby, no reward, 160 clips | 0.816 | 0.867 | 0.753 | 0.835 |
| unlike x reward error, 160 clips | 0.807 | 0.855 | 0.743 | 0.824 |
| the same, reward shuffled | 0.805 | 0.848 | 0.744 | 0.823 |

- The goal's share of the ridge reference (real minus shuffled labels) is +0.02 to +0.04 at n 250 but only +0.004 to +0.012 at n 1000.
- Even the simplest version (low mean corr^2 with 32 nearby HNs) gives 0.867 / 0.832 at n 1000.

B. Second layer of 1000 HNs, each keeps the 8 of 64 offered sources that best match the reward (weight = corr); 2 nets each:
- In 16 of 16 nets the reward-chosen sources were WORSE than the same net with sources shuffled (g1 0.852-0.868 vs 0.872-0.887;
  g2 0.816-0.836 vs 0.839-0.858), and about equal to a reward shuffled over clips. Same for plain reward and reward error, 24 or 240 clips.

C. Lorenz-96, every 2nd site, F 8, keep 600 of 3000, 2 untuned settings, validation time units: random 0.134 / 0.129; reward-chosen
  0.122 / 0.134; best ridge reference 0.142 / 0.146 (best with shifted goal 0.134 / 0.124). All 3000: 0.144 / 0.146. No clear gain.

Not shown: that a policy could not use the signal better than these fixed stand-ins. The probe-B harness has no positive case for a goal
signal (it does detect the shuffle gain); the probe-A harness detects a rule that works.

## Shared by the three games
- **Parallel trials**: one body lives M = 8 streams at once (same weights, separate activity). Forward cost x M is counted in development.
- **Reward from the environment, in blocks**: speech: in a block one word (or a set) is good; r = +1 / -1 at clip end. Lorenz-96: r(t) = next
  change of one visible site; the site changes per block. r uses fit-pool labels / the training trajectory only, never val or TEST.
- **Why one scalar works at N >= 4000**: the reward depends on the stimulus, not on what one HN did, so the noise of an HN's corr with it is
  ~1/sqrt(clips) at any N. A reward for the net's own trials is different: signal per HN ~sqrt(trials / N), so 1600 trials at
  N 4000 give ~0.6. I dropped such a game for that reason.
- **Code**: try-and-keep / look-again unchanged except: one more ring (dopamine at the pair times, pairs taken at clip ends), one more feature
  per synapse / candidate, corr(pre, dopamine), and one more HN observation, corr(own x, dopamine). dev_stream must also return r.
- **Cost (estimate, not measured)**: now 0.74x forward with 3 corrs per synapse look. One more corr adds at most a third: <= ~1.0x at M 1,
  lower at M 8 because calls do not grow with M. Every op charged in cnt["obs"].
- **N/P**: P ~420-450 (now 402), so N 4000 gives ~9.
- **Framework**: ES on the global return stays the only learner; the policy writes every weight. FLAG for the auditor/user: corr(own x, dopamine)
  is a per-HN statistic. It is only an observation, but it is close to "don't chase per-HN statistics". r is also a label in disguise.

## 1. NICHE (most likely to beat random nets; the dopamine is probably not why)
- Rule: an HN also sees how alike it is to 8 HNs drawn from its usual candidates (mean corr^2), plus the dopamine features above. It may rewire,
  divide or die as before; nothing is paid or forced. Dopamine = r; no output needed.
- Biology: lateral inhibition between cells; ants leaving a task that is already crowded.
- Extra cost: 8 more corrs per HN call, estimated total <= ~1.3x; to be measured before launch.
- Pre-check (~10 min, 1 core): probe A made honest: dropped HNs really removed and redrawn, N 2800 running, 20,000 fit clips, 3 nets, against
  random and against own parameters shuffled over HNs. KILL if the gain is < +0.005 on either comparison, on g1 or g2. Same on Lorenz-96 / 2 (< +5%).
- Risk: at N 2800 with 20,000 clips random nets reach 0.93-0.94, so the gain may shrink to nothing.
- Odds: beats shuffled and tuned random ~15%; because of the dopamine ~3%. Run it with a dopamine-0 twin to tell the two apart.

## 2. REWARD ERROR
- Rule: dopamine = r - V. V = mean activity of the value HNs of the active block (one small group per word / site, seeded like motor HNs).
  What the net already predicts stops giving dopamine, so HNs are drawn to what is still missing.
- Output: yes, the value groups. Inside CLAUDE.md: an I/O rule like the motor groups; the policy writes their synapses; no error is sent to
  individual HNs. FLAG: an HN must not see its own weight onto a value HN together with the dopamine; that would amount to one step of backprop.
- Code: also needs n_seed_out > 0 on speech (trykeep.init now forbids it).
- Pre-check (~6 min, 1 core): probe B with sources picked at random and only the WEIGHTS set by reward error. KILL if real minus shuffled
  reward < +0.005 on g1 or g2. The version that also picks sources has already failed.
- Odds: ~4%.

## 3. GOOD OR BAD STIMULUS (cheapest, no output)
- Rule: dopamine = r, a random half of the words is good in each block; an HN sees only its own life, so HNs born in different blocks can
  tune to different things. Biology: a tone paired with dopamine-cell stimulation gains area in auditory cortex (Bao et al. 2001).
- Pre-check (~6 min, 1 core): as game 2 with r; same kill number. The source-picking version has already failed.
- Odds: ~2%. Useful mainly as the dopamine arm of game 1.

## Cheetah rule
The cheetah has no trained readout, so these checks cannot be run on it as they stand. I found no placement-shuffle number for it in brief.md, so I cannot say
whether it would have passed. Per CLAUDE.md, treat the kill numbers as advice, not as a gate.

## If the goal must matter
Placement has to matter when the net's own output is the score (regime B: no trained readout; the value groups give the answer). That is a
different success test and needs the user's decision.

Sources: Bao 2001 (nature.com/articles/35083586); reward-gated rewiring, Kappel 2018 (arXiv 1704.04238); perturbation learning slows with noise
dimension (NeurIPS 2003, f8b932c7); global error broadcast (arXiv 2106.04089); evolved nets beat random ones at smaller size (arXiv 2403.15869).
Read as search summaries, not in full. Probe scripts (temporary): /tmp/claude-0/s/096983702403/scratchpad/{pre3,shape,niche}.py

## Result: NICHE pre-check FAILED (2026-12-30, scripts/niche_check.py, runs/niche/PRE_*.log; validation, 12000 fit clips, N 2800, real removal and redraw)
random / niche / turnover: g1 0.9297/0.9277/0.9305, 0.9301/0.9252/0.9347; g2 0.9287/0.9233/0.9278, 0.9319/0.9278/0.9269. Below random in 4/4 although the HNs did
become less alike (mean corr^2 0.56 -> 0.42). The scripted stand-in says nothing about a policy using the signal better. Game not built.
PARTIAL VIEW, hand-built delay chains vs tuned random (CONTROL, TEST time units): every 2nd site N 1000 0.184/0.193 vs 0.203/0.197; every 4th 0.199/0.194 vs 0.197/0.200: this hand-built structure does not beat random nets either. N 2800: runs/l96/PARTIAL_chains_k2_N2800.log.
