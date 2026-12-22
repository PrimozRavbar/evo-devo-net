# Game design queue (researcher designs, phase 9)

Status: built+audited: twins, consolidate (running), policy-anchor. Building: castes, colonies.

## Gap-junction ensembles (rank 1, new games batch)
Agents open/close junctions to neighbours (per-candidate Bernoulli). Coupled HNs mix activity one hop per
step (forward only) and share one noise sample; pay = dop x shared noise trace pooled among DIRECT partners only
(star groups, no chains). Free riders get cut (policing). Junction upkeep cost. Learning cost < 0.05 fwd.

## Oscillator HNs: --neuron osc --osc-frac f
Hidden HN i: phase th, amplitude r; own params nu in [0.5,4] Hz, R in [0,1], kappa in [0,2]; dt 0.05.
u = sum w x_in; th += dt(2 pi nu - kappa u sin th) + s_th eps; r += dt a (R - r); x = r cos th.
Op TUNE: Gaussian steps (dnu, dR, dkappa). Evidence: q_th = l q_th + eps, q_r = l q_r + rho;
z_nu += dop q_th; z_R += dop q_r; z_kappa += dop q_th (-u sin th); post for axon credit lq += eps(-kappa sin th)
(--osc-raw-trace: eps only). Pay: dnu z_nu + dR z_R + dkappa z_kappa (per-neuron normalized). Obs: nu,R,kappa,sin,cos,EMA.
Cost: forward ~ +30%. CONTROL (declared): frozen random-nu oscillators, no actions.

## Clonal selection, frozen weights: --game clonal
Ops NOOP, DIVIDE (bank > div_bank; child = parent w + w_delta w_max clip(f.z); bank split), DIE, CONTEST(k)
(target full, max_in 4; challenger axon on probation one segment vs a random incumbent; both collect
e = w zn; lower e loses its axon). Income per slot slot_pay tanh(EMA e); constant upkeep + axon cost; death if bank < 0.
No edits. Exclusive with twins.

## Earlier batch
Twins (antithetic division), explorer/consolidator castes, clonal colonies with policing.

## From log analysis (researcher, phase 9)
- Collapse: u (motor saturation) drifts down 25-30 it before ret collapses; afterwards policy freezes ~97% NOOP,
  entropy ~-1.1 (absorbing). s2 never learned: entropy 2.15 -> -0.03 by it 30, before reaching saturation.
- Queue: (a) entropy-coef 0.01-0.03 (standard MAPPO setting) on LAT; (b) slow local observations: own output deviation
  from long-run mean, tonic dopamine (slow G minus running best); (c) consolidation with agent-chosen hold time.
- NOT used: per-agent heritable random code (equivalent to the HN markers the user removed).
- Audit b198857: colonies PASS, entropy-coef 0.02 PASS, castes FAIL (cost: explorer-noise scatter every step ~ f x forward).
  Fix queued: explorers hold noise samples for local_stride steps; recompute the explorer-driven input once per stride.

## Protocol (declared before launch)
- Screen: seeds 0 and 1, 150 iterations, N=4096, LAT base command + the design's flags; two designs at a time. All reported.
- Full: designs that reach ret > +250 in a screen seed get seeds 0,1,2,4 x 600 iterations. All reported.
- Screen order: entropy 0.02; colonies; twins; policy anchor; castes; junctions; osc (+ osc-frozen CONTROL); slow-obs; consolidate-choose.

## Engineering (researcher, phase 9) — no learning-rule change
1. CSR forward over existing axons (10-20x forward). 2. Batched synapse statistic via sampled_addmm once per segment
(20-40x). 3. Apply/observe for decider rows only (~20x apply). 4. OMP threads per run. 5. Fuse O(N) ops.
Expected N=4096: ~2-3 s/it/core (now ~20). Scaling blocker: set_candidates allocates (B,N,N) int16 (16 GB at 64k).
Plan: int32 indices, receiver-row layout with max_in capacity, preallocated N_max grown by agent DIVIDE.
Task too small for large N (linear 17x6 policies competitive, ARS 1803.07055): later tasks = multi-task cheetah/Ant
(target speed/direction inputs, switching mid-life), Ant/Humanoid with rangefinders, Meta-World MT10.

## Next world: Cued-Switching Cheetah (researcher)
4 tasks {fwd, bwd, fwd 1.5 m/s, bwd 1.5 m/s}; 4 one-hot cue sensor HNs (21 sensors); switch at segment boundaries,
geometric mean 1000 steps (min 300). Variant A: cue always on. Variant B: cue on 20 steps after a switch (memory).
Reward run: sgn*vx - 0.1 sum u^2; speed: -|sgn*vx - 1.5| - 0.1 sum u^2. Dopamine unchanged (TD, linear V(sensors)).
Plug: cheetah.py :90 N_OBS, :98 _ports (cue kind), :210 scale, :221 task draw, :244 _obs, :248 _act.
Gate first (CONTROLs, 2 seeds, 1M steps): ARS linear (A), PPO-MLP 2x64 (A), PPO-MLP (B). Pass: MLP solves A,
linear >= 30% worse on one direction. Else use B, then Ant 8 directions.
- Clonal (b524519): built, smoke FAILED: untrained policy picks DIE ~15%, population extinct by it 4; no contests landed;
  contest mask costs 6.48x fwd (O(N K) x3 per step). Parked: needs a researcher design for death (no forced rule) and cost fix.
- Clonal redesign (researcher): --clonal-death neglect (no DIE op; death only by bankruptcy), optional --die-gift
  (bank shared to live neighbours), --trophic T (each live target hands out fixed T(1+dop) per step, split among its
  input axons by relu(w zn); auditor must rule: one-hop fixed budget, no chaining), --growth-cone 1 (one probation
  axon above max_out), O(deciders) contest mask. Test: 30 it smoke, then 150-it screen. Build after speedup merge.

## Status 2026-12-20 (afternoon)
- Audit: CSC world (7b3b803) PASS; csc_ars/csc_ppo PASS as CONTROL. Clonal redesign (2b45e70) mechanism PASS (trophic one-hop), cost FAIL at N=256 smoke (clonal 1.22x fwd, hebb 3.33x). Re-measuring at N=4096 / local-stride 25.
- SC_ENT (entropy 0.02), 150 it, final/best: s0 -159.2/-77.5, s1 -224.9/-142.7. Did not reach +250: FAILED screen.
- SC_TWIN killed by container restart at it 105/95 (best +462.2/+455.4, logs scratchpad a/killed2). Reached +250 -> full run FULL_TWIN s0,1,2,4 x 600 launched 13:22.
- SC_COL killed at it 65/70 (best +435.1/-153.4). Reached +250 on s0 -> FULL_COL queued after FULL_TWIN.
- CSC CONTROL gate at 1M steps: no learner solves switching (ret_f15/b15 -1000..-3000 for ARS-A, PPO-A, PPO-B, PPO-GRU-B s0). Inconclusive at this budget.

## Researcher round (2026-12-20): designs, not built
Diagnosis: pay is a slope (edit x z), not a level; editing is a public good with one-off private pay; NOOP is free, no stake, no death -> absorbing NOOP. Cure as a game: income = rent on currently useful held assets; survival depends on it.
1. Game A `--game trophic` (extends clonal): each live non-sensor HN issues fixed T per step, split once per segment over inputs by s_ij=|w|*relu(sign(w)*zhat-theta); unclaimed -> capped demand stock S_j (50*T*seg). Upkeep 0.5T + 0.01T/axon + 0.01T*sum|w_out|; DIVIDE 20T (bank>200T, dormant neighbour place), twin split w+/-delta, bank 50/50; death by bankruptcy. Reward = delta bank. Obs: bank, income EMA/trend, age, target stock, share, zhat. n-max 16384. Cost ~0.5F. Predict live 2k->10k+, NOOP<85%, >=1 seed >+250.
2. Game B `--value-port`: 7th output HN (noise-injected) adds V_port to critic; dopamine delta = r + gV' - V; second synapse stat z_v from -(delta^2 - EMA) * post; evidence z_r + beta z_v. Cost +0.05F. Runs on LAT. Predict EV>30% at it 50; falsified <10%.
3. Policy: own features + private state h (R^8, starts 0, written only by agent WRITE action, inherited at DIVIDE). ~15k params for 16k-64k HNs. NEEDS user/auditor ruling (resembles removed heritable codes).
4. Game C `--game stigmergy` (on A): colony territory on place grid, fission at 64, pooled Delta-bank with same-colony place neighbours (1 hop), MARK writes [z,1] to a pheromone field (decay 0.8, diffusion 0.1), border-only POLICE. Ablation + shuffle controls.
Ranking: A, B, policy-h, C.
- Clonal at N=4096 (e07f58b, 4668134; --clonal-lazy --clonal-every 4): hebb+clonal 0.66-1.10x fwd, policy 4.3-8.5x (100k deciders/it from churn wakes). 30-it smoke s0: live/env 4096->5042->4604, ent 3.07->0.14, NOOP 1.00 by it 30. FAILED (cost + NOOP collapse). Superseded by Game A.
- Value port (bd6ff54, branch value-port): audit PASS; +0.10F. SC_VP screen queued from its worktree.
- FULL_TWIN at it ~130: s0 -577.5, s1 +267.1, s2 -473.9, s4 -223.4; b/d 0/0 (no divisions occur).
- User rule (2026-12-20): total learning cost must be well below backprop for every game; games whose rules need backprop-like cost are not tested. FULL_COL dropped: measured cost ~1.9x fwd (hebb 0.70 + policy 1.03 from ~39k deciders/it, SC_COL log). Auditor instructions updated.
- Cost re-check (auditor, new rule): queued designs PASS on measured/projected ops at 4096 (ANCH ~0.48, JUNC ~0.56, OSC ~0.43, OSCFROZEN ~0.41 CONTROL, SLOW ~0.46, CCH ~0.47, A05/A1 ~0.44, VP 0.58 measured); CAST needs a 4096 timing run. Kill any run whose first cost/fwd line exceeds ~1.0x ops.
- Wall-clock caveat: base wall ~2.8x fwd at 4096 (hebb 1.48 policy 0.60 apply 0.58, fwd 0.71s) after the 10.9x forward speedup: implementation overhead of small bookkeeping kernels. Engineering task queued: fuse bookkeeping to bring wall well below 2x.

## HN redesign round (researcher, 2026-12-20)
R1 metabolic stochastic-spiking HN (`--neuron spike`): stochastic LIF, p=sigmoid((v-theta)/T), Bernoulli spike, reset+refractory; event-driven scatter forward (rho*N*K adds); sensors Bernoulli, motors continuous filtered current; burst b in {1,2,4}; post-signal eps=s-p replaces injected noise. Agents TUNE (theta, tau, T, burst, refractory) besides EDIT/CONNECT/CUT/DIVIDE; decide on own events (every 64-128 own spikes, bank move, max interval). With Game A: spike cost c_s*b per event, transmission cost c_syn*sum|w_out| per own spike. Est. learning ~0.25F (~0.12x backprop); needs fused numba kernel for wall-clock. Tests: (a) timing at 4096 and 65k, (b) LAT+spike screen, (c) Game A + spike.
R2 dendritic branches (D=4 plateau subunits, agent BRANCH action, per-branch trophic split). R3 glia energy tiles (constant refill, territory; with Game C).
Build order: fused event-driven kernel -> R1(a),(b) -> R1(c) -> R2 -> R3.

## Games round 3 (researcher, 2026-12-20), all on Game A, each <=0.02F extra
1. Harberger slot market `--tr-slots harberger`: holder sets price v_ij at EDIT/SET_W; pays tau*v_ij per segment to receiver (forward, one hop); op TAKE: candidate pays v_ij to incumbent and takes a full receiver's slot (weight from its latent edit). Predict b/d>0 by it 30, turnover 1-5%/segment. Falsify: prices ~0, no takes, no births. Auditor: rule tax + sideways price is not pass-on.
2. Forecast-bond baseline `--tr-forecast`: HN posts forecast f of next-segment mean dop, paid by fixed Brier score; z uses (dop - mean local forecast). Predict forecast R2>20%, zc up. Falsify R2<5%. Auditor: agent-forecast baseline is a game rule, not external learner.
3. COPY op `--tr-copy`: copy a neighbour's (shared-target) weights w <- (1-a)w + a w_k + delta, pay teaching fee c*T. Predict COPY 1-5% of decisions.
4. Red Queen parasites `--tr-parasite`: child may choose parasite at DIVIDE; drains host bank, paid by -dop x contribution; hosts CUT (police). Riskiest.
Ranking 1,2,3,4. Demurrage variant not recommended.
- Game A built (3bb5ade, fcb5ae9), not audited. 30-it smokes N=4096 start, n-max 16384: live/env 4096->7545->6018 (s0), 4096->11913->8974 (s1); NOOP 0.96-0.97; ret it30 -537.3 / -467.6; bank/T ~10^4 (income > upkeep). Cost ops hebb 1.2-2.1 + policy 1.9-7.4 + ppo 0.4-0.7 (x fwd); lean wake probe still ~3.3x. FAILED (cost). Causes: churn wakes (~50% out-axon-lost), few axons/HN (12-22) so O(N) stats dominate the tiny forward, dormant places computed every step, dense apply. Next: compact live-place layout + rows-only apply (engineering), then Game A v2 with >=100 axons/HN.
- Container restart 16:07 killed FULL_TWIN s0/s1/s2 at it 565/555/590 and SC_VP s0 at 115 (logs a/killed3); s4 finished: final -596.3, best -100.6. Relaunched 18:22. Checkpoint/resume being added.
- Wall-clock (branch fast-wall 67cd04a, numba kernels, exact: model.pt identical, zcorr diag ~1e-9): old honest learn-wall was ~6x fwd at 4096 (untimed CSR build/nonzero/sampled_addmm). New learn-wall 1.47-1.65x at 4096, 1.04x at 16384 (old 3.87x). Next: relax bitwise exactness (compact per-axon layout, valid-slot sampling), extend to twins/value-port/trophic; target <0.5x.
- Checkpoint/resume (6c1aa16): exact (it 6-10 identical after resume, LAT/twins/clonal/trophic/N=4096). Queue now runs with --save-every 10 --resume from /home/user/evo-clean at 6c1aa16.
- Spiking HN R1 (branch spike-hn 49817b6, unaudited): spike forward 0.29-0.30x rate forward (kernel, N=4096 and 65536), ops 0.084x. 30-it smoke s0: ret -205 -> -135, rho 0.050 -> 0.016, NOOP 0.96. Learning ops 0.55x RATE forward but 9.5x SPIKE forward (hebb 5.8x) -> fails cost against its own forward. Principle adopted: once the forward is cheap, every bookkeeping term must scale with events (spikes, decisions), never O(N) or O(axons) per step. Next: event-driven traces (lazy decay), spike-count wake, sparse layout for N=65536.
- SC_VP screen (150 it): s0 final +162.1 best +444.3; s1 final -211.0 best +558.4. Reached +250 -> FULL_VP s0,1,2,4 x 600 queued (worktree /home/user/evo-vp, fc27f65 = checkpoint + value port, checkpointed). Mechanism check: ev_port ~0 throughout (-0.016..-0.002 at it 150) -> port does not learn value; spec falsifier (EV<10% at it 50) met. Judge on ret only.
- SC_ANCH s0: final -209.7 best -174.6 (FAILED screen). s1 running.
- fast-wall round 2 merged (66fb37b; relaxed exactness, numba dep + fallback; awaiting audit). Learn-wall LAT: 1.10-1.41x fwd at 4096 (op floor ~0.45x), 0.72-0.78x at 16384 (falling with N). Trophic (Game A): learn-wall 13-19x at 4096 and 18-24x at 16384, ops 4-7x fwd -> fails "well below backprop" by design (policy over 320 candidates per decider + per-neuron work vs tiny forward). Not tested further in this form.
- SC_ANCH s1: final -251.2 best -94.5 -> SC_ANCH FAILED screen.
- Restart 2026-12-20 ~20:30 killed FULL_TWIN s0/s1 (it 325/335, no ckpt; logs a/killed4); rerun from scratch with ckpt. FULL_VP s0 resumed from ckpt at it 440; FULL_TWIN s2 resumes from ckpt.
- fast-wall audit PASS (engineering only; same factors/obs/deciders/payments; logp=evaluate; numba fallback). Remaining screens (CAST..A1) run from /home/user/evo-fast2 at 66fb37b; FULL_TWIN stays on evo-clean 6c1aa16 for consistency across seeds.

## Cheap-by-construction economies (researcher, 2026-12-21), cost fixed before runs
Budget R = [h + E1:(2M+10)K/W + (P + E2:2KM + 4K)/D]/(2K+3) + 0.09(4096/N)(P/37.5k); K=128, M=16 ring samples (S=8), W=256 staggered settlement, D=1024 mean decision interval, C=8, P=18k. E1 0.20F (0.28 at wake cap), E2 0.14F (0.21). K>=100 is structural (h/(2K)=6/K).
Shared: S1 fixed K=128 out-slots (ELL), REWIRE replaces CONNECT/CUT, w=0 = cut. S2 per-HN fee f + c_w*sum|w_out| (lazy). S3 wake on own timer (mean D) + own bank crossings only. S4 small policy (24->48->48, ~18k flops). S5 reward = own net income + 0.5 x living children's net income (one generation). Ring-buffer z replaces all-axon z every segment (touches learning; audit).
E1 neurotrophic slot economy: target issues T/step (motors 8T), staggered settlement every W splits T*W by relu(w*zhat)/(s0+sum), unclaimed vanishes; T=2f; DIVIDE bank>200f, fee 20f, twin w+/-delta; bankruptcy death.
E2 territorial saliency: 8x8 place tiles, pool R=32f/step split by relu(v_i)/(v0+sum), v_i = sum dop*lq_i*x_i (node perturbation lesion value); empty tiles pull division.
Tests: T0 cost dry run (N=16k, 65k; drop if ops>0.30F), T1 30-it smoke, then screen. Round-3 games re-based (Harberger <0.003F, forecast +0.004F, COPY <0.005F).
- Design audit E1/E2: PASS with conditions (cost vs active-slot forward too; no per-step O(axons); writes only from agent actions/bankruptcy; T/R fixed, unclaimed vanishes; lazy charges exact; kin term from net income, one generation, no transfer; own-event wakes only; count GAE loop ~0.08F and noise RNG). E2 flaw: fixed total pool caps N (64 tiles x 32f -> N<=~2k at 4096 places); fix before building. E1 build started.
- Spiking HN round 2 (spike-hn 5a41f41/9055cd3/93f5dbb, unaudited): event-driven traces, spike-count wake, N=65536 builds. Cost FAILED: learn/spk_fwd 1.77 (4096) / 1.20 (65536); learn wall 3.2-4.3x spike fwd (dense O(N*K) decision path: observe all, clone apply; policy ~0.8 per spike flat in N). CONTROL pair 30 it s0 same code: rate ret it30 +269.3; spike -210.9, ent 0.09, NOOP 0.97 -> spike did not learn. PARKED: revisit on top of E1's event-driven decision path (observe/apply only woken agents, small policy, long wake interval).

## Researcher round (2026-12-21): E2 fix, G2, G3
- E2 fix: keep 32f per 8x8 tile (r=0.5f/place/step) but grid G=2^18 (2^19 for 256k); carrying capacity N* ~ rG/(f+c_w sum|w|). Lazy exact tile stock (cap 64 steps), saliency posted at own staggered settlement, claim=min(stock, RW relu(v)/(v0+S_t)); N0=4096 spread uniformly; DIVIDE to empty place in own/adjacent tile else refused (no fee). Log N, N*, issued vs rGt. Cost ~0.14F.
- G2 tile tournaments (on E2/E1): every E=4096 steps (staggered by tile) rank members by own net income; top quarter fixed prize, bottom quarter fixed fine (vanishes). Obs: own rank, rank EMA, epoch phase. ~0.16F. Ablation: tile-mean income to critic only.
- G3 reserve labour: WORK/RESERVE mode chosen by agent; reserve fee 0.05f, no compute; WORK x=relu(u-theta), energy fee per active step; only active senders scatter; DIVIDE -> child in RESERVE. Wakes: WORK every 1024 own active steps, RESERVE every 16384 steps + bank crossings. Cost formula vs active-slot forward ~0.22F at a=0.05. Kill if a<0.03.
Ranking: E2 fix, G2, G3.
- E1 built (0f1d0a9, econ.py; 113 tests). T0 random-policy CONTROL: ops/dense F 0.167 at 16k and 65k (flat), vs active-slot F 0.66; 65k fits (2.2 GB). 30-it smokes N0=4096: s0 ret -184.4 -> -260.4, live 4096 -> 6737, op mix 91% REWIRE; s1 -218.6 -> -244.6, live 5892; bank/f ~8000 (too rich), active/HN 24-26 of 128; ops/dense 0.19, vs active 0.91-0.99; learn wall ~0.73x fwd. No learning in 30 it. Code audit pending (active-slot cost condition <=0.5x).
- E1 code audit: FAIL on cost vs active-slot forward (0.66 CONTROL 65k; 0.91-0.99 trained smokes; target <=0.5; per-HN fixed costs hebb/policy/O(K) settlement scans over empty slots don't shrink with ~25-31 active of 128) + locality fix: live_frac (global) must leave the actor obs (critic ok). All other 7 conditions PASS. Re-audit needs trained run with vs-active <=0.5 and obs fix.
- E1 diagnosis (researcher): B1 unnormalized returns on shared actor-critic trunk (v_loss 2e5-1e6, pi_loss rising) -> arbitrary op collapse; B2 saturated obs (tanh bank); B3 motors decide with reward 0; DIVIDE mask ignores free place (~50% no-op divides), fee not in net. Design: income independent of evidence (z normalized by own RMS), init_w 0.03 too small for hidden noise to reach motors, minting grows with N (no carrying capacity), kin r 0.5 too low for clones, active 25/128 (fill by 1 REWIRE per decision). Round 2 implements B1-B3, D1 gain-1 init, D2 chance-scaled z with break-even T and s0, D3 init_active>=64 and c_w from formula, kin r=1, active-only settlement, live_frac out of actor obs.
- FULL_VP final/best: s0 -260.0/+444.3, s1 -207.4/+558.4, s2 -182.6/-115.6; s4 running (it 240 -393.0).
- My error: SC_ANCH was re-queued and ran again on fast code (00:38-01:10), appended to the same logs (a/SC_ANCH_s*.log hold both runs). Second run final: s0 -356.9, s1 -149.4 (bests -155.6/-94.5 across both). Still FAILED; ~1 CPU-hour wasted.
- E1 round 2 (238685e): (i) B1+B2 PASS (v_loss 0.56-2.98, pi_loss -0.003/-0.002). (ii) CONTROL 16k: z>2 = 0.075 vs 0.05 chance (signal above chance), but live 16384 -> 5152 in it 1. (iii) full set 30 it: population collapse 4096 -> 972 (it1) -> 126/140 per env; ret it30 -104.4 / -202.4; active/HN 10-11; vs active-slot F 7.4-8.0 (tiny net, fixed costs). FAILED. Cause: initial accounting (fee = 2f from step 0, income needs zhat warm-up + full fan-in; bank0 100f too small). Round 2b declared before launch: bias-corrected zhat EMA, s0 from actual fan-in, bank0 = fee0*W*2.
- E1 round 2b (4c94768): start-up die-off fixed (it1 deaths 135/197), but 30-it runs decline 4096 -> 1410 (s0) / 1139 (s1); ret it30 -262.9 / -164.3; REWIRE 0.52/0.68; active/HN 56 -> 21-23; survivors bank/f 15-17k; vs active-slot F 1.70/2.02. FAILED. CONTROL 16k: vs active 0.464, z>2 0.093. E1 stopped after 3 rounds (no more patching on results). Signal SNR question sent to researcher.

## Credit SNR analysis (researcher, 2026-12-21) — key finding
- Paid evidence is noise: LAT/TWIN/CON/ENT mean zcorr ~0 (|<=0.001|, sd 0.01) -> per-segment per-axon SNR <= 0.009; theory 0.0025-0.01. Causes at LAT settings: motor noise 0.5 vs hidden 0.1 (25x variance) swamps hidden signal; only ONE informative dopamine sample per segment (stride 25, s=0 sample is pure noise for hidden); depth attenuation (~0.38x per hop). N enters via far-from-motor majority and supercritical loop gain (w>~0.08) where background grows with N.
- E1 z>2 excess (7.5-9.3%) is a null-variance artefact, not signal (Gaussian null 4.55%, heavy-tailed product ~6.2%). E1 REWIRE dominance = chance exploit: fresh slot's bias-corrected zhat has var 1 vs settled 0.18 -> 2.4x more claim from noise.
- Bound: one scalar dopamine per step, independent perturbers -> sum_j SNR_j^2 <= 1 per independent dopamine sample, whatever N. Large N needs bounded number of independently credited units or more dopamine samples.
- Designs ranked: D1 block-summed dop*lq over all steps (x sqrt(stride/tau), free); D2 equal exploration noise or agent-chosen noise level with energy cost (up to 25x SNR^2 hidden); D3 paired antithetic bodies (delta_A - delta_B, ~100x SNR^2, forward x2; needs ruling); D4 kin/colony-shared noise (junctions; only design whose SNR does not degrade with N); D5 evidence windows aligned to decisions (x sqrt(D)); D6 reliability inputs to policy.
- SNRDIAG CONTROL (frozen net, no learning): N in {1024,4096,16384}, split-half SNR per target by hop distance; conditions base / motor_noise 0.1 / init_w 0.079, 0.2 / antithetic; E1 shuffle null. ~1-2 CPU-h.
- Design rulings (auditor): D1 PASS (B>=16, active slots, evidence never writes w); D2 PASS both (fixed constant / TUNE sigma with fixed c*sigma^2, count RNG); D3 FAIL for the system (second body's forward is learning cost >=1x fwd, same order as backprop) — CONTROL only in SNRDIAG; D4 PASS (junction terms, star groups, neuron-level noise); D5 PASS (same normalization fresh/settled, own evidence, pay at own decision); D6 PASS if null is own running variance or constant. Estimator changes allowed if declared before launch and applied to every evidence game; E1 stays stopped. Code target <=0.5x active-slot forward, not growing with N.
- SNRDIAG CONTROL (970ba59, frozen LAT net, R=400): hidden HNs show NO detectable per-node credit signal at any hop, N (1024/4096/16384) or condition (motor noise 0.1, init_w 0.079/0.2): all |s| <= ~0.017/segment, within +-2 sd of 0, no consistent sign; all-step sum no better. Motors (n=12) show signal (s 0.06-0.10 at N16384, init_w 0.2, motor noise 0.1). Depth not limiting (almost all within 2 hops via k-far links). E1 shuffle null: real-minus-shuffled z>2 = 0.0000 (s0), +0.008 (s1) -> E1 excess was artefact. Consistent with the bound sum_j SNR_j^2 <= 1 per dopamine sample (8k hidden -> s ~0.01). Conclusion: per-HN credit from one global dopamine cannot work at large N; credit must go to a bounded number of units (groups) or to few perturbers at a time.

## Status at pause (2026-12-21 ~04:45)
- FULL_TWIN final/best: s0 +399.0/+462.2, s1 +159.7/+506.0, s2 -576.9/-123.9, s4 -596.3/-100.6. (twins had no births/deaths: b/d 0/0.)
- FULL_VP s4 final/best -392.7/-82.3 (all 4 seeds done; none held a gait at the end).
- Screens (150 it, final/best), fast code 66fb37b: SC_CAST s0 -595.1/-160.4, s1 +444.2/+444.2 (cost ops ~0.59 fwd); SC_JUNC s0 +102.4/+371.8, s1 -594.9/-144.6; SC_OSC s0 +281.8/+456.8, s1 +284.0/+348.7; CTRL_OSCFROZEN s0 -212.3/-76.0 (CONTROL); SC_SLOW s0 +323.2/+437.4, s1 -140.0/-140.0. Reached +250 (protocol -> full runs): CAST, JUNC, OSC, SLOW. Note SNRDIAG: hidden credit is noise, so these returns cannot come from hidden credit; motor-level learning only.
- Killed by container restart ~02:15 (checkpointed, resumable with RECOVER.txt): SC_CCH s0 it 60, s1 it 90; SC_A05 s0 it 95 (best +495.7), s1 it 65 (best +377.3). SC_A1 not started.
- Bounded-credit-unit designs (researcher): G1 kin-linked syncytia (child copies parent's held noise along kin link; SPLIT/JOIN ops; own out-of-sample pay; group x presyn separable statistic ~0.005F; total ~0.15-0.2F); G2 exploration licences (E per env, local PASS/DROP/CLAIM, only holders perturb); G3 budding colonies competing for motor slots (G1 + E1 rent). Pre-check SNRDIAG-G (CONTROL): G in {4,16,64,N}, PASS if s_g>=0.05/segment at G=16 at N 1024 and 16384. Not built, not audited (flags: inherited stream identity vs removed markers; coherence via local copying only).
- 2026-12-22 SNRDIAG-G (CONTROL, declared before launch, diagnostic only, no learning): `--snr-diag 400 --snr-groups G` shares hidden noise within G index-block groups; group statistic = sum of members' all-step statistic. Estimators: split-half rho and per-target unbiased t-based s. Runs: N 1024 G 0/4/16/64; N 16384 G 0/16. PASS if group s >= 0.05/segment at G=16 at both N.
  - RESULT SNRDIAG-G: FAILED. Group s (all-step, t-based) at G=16: N1k -0.0040, N16k -0.0272 (split-half -0.033/-0.028); G=4 +0.0064; G=64 +0.0154; all within noise. Even 256 coherent HNs leave no detectable dopamine trace: hidden->body influence is negligible at init (init-w 0.03, noise 0.1). G1 dropped (stop rule). Problem is influence, not only credit division.
- 2026-12-22 Researcher design "Endplates" (E slots per motor, holders drive motor directly at own gain g, rent, CLAIM/YIELD, prediction pay for non-holders). Not built, not audited (risk: slots/direct link may read as rule aimed at failure). Pre-check ENDPLATE (CONTROL, declared before launch, frozen net, no learning): `--snr-diag 400 --snr-holders 48 --snr-holder-g g`, P=48 random hidden HNs add g*output to a random motor. PASS if median holder s >= 0.05 at g=1 at N 1024 and 16384, null (non-holder hidden) within 2 sd. Also g=0.3 at N 1024.
  - RESULT ENDPLATE pre-check: FAILED. Holder median s: N1k g1 -0.0349, N1k g0.3 -0.0382, N16k g1 -0.0262; null median -0.036 (sd 0.048 = detection floor 1/sqrt(400)). Mean s2 holders +0.00064 (16k) vs null +0.00001; -0.00029 (1k). Even real motors: s -0.024..+0.046. Endplates not built. Finding: per-segment SNR of dop x noise is at the floor even for units wired to the body -> the dopamine signal (its variance) is the bottleneck.
- 2026-12-22 DOPDIAG (CONTROL, declared before launch, frozen net): motor/holder SNR under --dop-baseline ema / lms / td, N 1024, R 400, --snr-holders 48 g 1. Readout only (no gate): does the dopamine definition change motor s?
  - RESULT DOPDIAG (N1k): motor t-based s: td -0.031 (from EP run), ema -0.040, lms +0.170 (split-half all-step +0.159). Holders mean s2: lms +0.00160 vs null +0.00001 (~4 sd); ema -0.00012. The TD dopamine destroys the signal; lms dopamine gives motors ~4x SNR. Next: lms at N16k (CONTROL diag), then lms screen after audit.
- Screens resumed from ckpt (150 it, final/best): SC_CCH s0 +0.1/+533.5, s1 -250.6/-105.0; SC_A05 s0 +450.8/+495.7, s1 -269.8/+377.3; SC_A1 s0 -597.1/-182.7, s1 +376.0/+435.0. Mixed, motor-level only.
  - RESULT DOPDIAG N16k lms: motor t-based s +0.184 (split-half all-step +0.143); holders mean s2 +0.00135 vs null +0.00002, median s -0.029 (below 0.05). lms advantage holds at 16k; hidden signal detectable only in aggregate.
- SC_LMS (audit PASS, worktree /home/user/evo-lms at b1b77b9): BASE + --dop-baseline lms, 150 it, s0 s1. Running.
  - RESULT SC_LMS (150 it, final/best): s0 +351.0/+440.2, s1 -592.5/-98.9. Same bimodal pattern as td screens (s1 collapses to the -595 saturated-motor state, u 0.97). lms raises diagnostic SNR but does not change outcome at screen length.
- 2026-12-22 Researcher design "Ledger lineages" (private evidence ledger W from own antithetic trials x LMS dop; MAPPO KEEP/REVERT/EXTEND/DIVIDE; child inherits W/2; death by bankruptcy). Not built, not audited (risks: ledger-driven KEEP/REVERT vs scripted finite difference; W inheritance). Pre-check LEDGER (CONTROL, declared before launch, frozen net): LMS dop, 48 holders x 2 envs at g=1, R=1600, N 1024 and 16384; per-segment holder stats saved. (a) PASS if Spearman(first-half, second-half holder sums) >= 0.25 with permutation p<0.05; (b) offline replicator (death W<-3 sd, divide W>+3 sd, child W/2) PASS if survivors' mean true s >= +0.02 and <= 0.005 with shuffled dopamine. Fail either -> drop.
  - RESULT LEDGER pre-check (seed 0): (a) PASS: Spearman holders +0.545 (N1k), +0.641 (N16k), perm p<0.0005; non-holder hidden +0.003 / +0.037. (b) survivors' held-out s +0.128 / +0.186 (>=0.02 PASS) but declared null clause FAILED: one sign-flip null +0.071 / +0.028 (>0.005). Cause: holder pool has positive mean drift (+0.036/+0.049) and a single null draw is noisy (criterion miscalibrated). Not changed post hoc. Also: R=1600 holder mean s2 +0.0035 / +0.0051; motor s +0.27 / +0.31.
- LEDGER2 (CONTROL, declared before launch): same runs with seed 1, corrected (b): excess = survivors' held-out s - mean of 200 sign-flip nulls; PASS if excess >= +0.02 and survivors' s > null q95, at both N; (a) unchanged.
- Design audit "Ledger lineages": PASS with conditions C1-C8: C1 only KEEP changes committed weights, sign from MAPPO (KEEP+/KEEP-), size = agent amp, never from W; C2 trial weight = committed + sigma*delta, REVERT/timeout restore exactly; C3 delta/target/amp from policy; C4 W written only by ledger update and division split, no pooling/reading others' W; C5 event-rate cap in code; C6 measured non-forward ops logged, FAIL if not well below 2x fwd (target <=0.5x) or ratio grows 1k->16k; C7 fee, c, a, bankruptcy fixed; C8 all seeds full length; LEDGER2 is CONTROL only. Code audit needed before launch.
  - RESULT LEDGER2 (CONTROL, seed 1): PASS at both N. (a) Spearman holders +0.630 (1k) / +0.619 (16k), p<0.0005; non-holder hidden -0.014 / +0.008. (b) survivors' held-out s +0.147 / +0.202 vs null mean +0.046 / +0.043, q95 +0.130 / +0.119; excess +0.101 / +0.160 (>= 0.02). Caveat: holds for units with real influence only (holders at g=1); non-influential hidden HNs show nothing.
- 2026-12-22 BUILT `--game ledger` (ledger.py mixin; needs --dop-baseline lms, --max-agents). Constants (units T=tr_T=1e-4): a 0.2 (pay sd ~1 T/segment at D sd ~5.5), c 0.05, fee 0.2 (TRIAL, EXTEND), upkeep 0.05/segment, bank0 100, div_bank 200, T_max 8, amp 0.1 (axon) / 0.2 (gain), gain in [0,2], cap 0.3. First try a=2, fee 1, upkeep 0.25: 656 deaths/10 it at N1k (pay noise ruin) -> rescaled before the smoke. Smoke 10 it, seed 0 (not a result): ALL non-fwd ops/fwd it10 N1k 0.935 (ppo 0.537), N16k 0.445 (ppo 0.032); ledger ops 0.012/0.011; ret -241.9 / -256.3; b/d 0/0 both; trial fraction on falls 0.16 -> 0.02 (policy drifts to NOOP). Not audited yet (code audit needed before launch).
- Code audit ledger (8fd570f): PASS. Condition: 4k cost/fwd must lie between 1k (0.935) and 16k (0.445); flag cost failure if 4k > ~0.6 or 16k > 0.5. Constants frozen.
- SC_LED launched (worktree /home/user/evo-led at 8fd570f): BASE + --dop-baseline lms --game ledger, N 4096 (max-agents 5120) and N 16384 (max-agents 20480), 150 it, seeds 0 1.
  - RESULT SC_LED4k (150 it, final/best): s0 -137.6/-99.8, s1 -191.5/-130.0. FAILED: population extinct (b/d 0/8146 by it 120; deaths start it ~75); ledger pay mean ~0 (W_led -2.1/-2.6), fixed upkeep+fees drained all banks at the same rate; 0 divisions. Cost while alive 0.50-0.53 fwd (within 1k-16k band). Consistent with pre-check caveat: hidden HNs lack influence, ledger has nothing to select. Design dropped (stop rule; constants frozen). 16k seeds running to full length.
- 2026-12-22 WDIAG (CONTROL, declared before launch, frozen net): hidden credit SNR vs initial weight scale. N 4096, LMS dop, R 400, --init-w 0.1 and 0.3 (base 0.03). Readout: hop-1/hop-2 t-based s and split-half; signal if hidden s >= 0.05. Diagnostic only.
  - RESULT WDIAG (N4096, LMS): init-w 0.1: motor t-s +0.165, hop1 -0.009, hop2 +0.004; init-w 0.3: motor +0.056, hop1 +0.003, hop2 +0.003. No hidden signal; weight scale is not the lever.
- 2026-12-22 LICENCE pre-check (CONTROL, declared before launch, frozen net, LMS): only P licensed hidden HNs (random, no motor link) perturb, noise amp 1.0; all other hidden noise 0. Runs R=1600: N4096 P=16, N4096 P=64, N16384 P=16. PASS if licensed units' split-half Spearman >= 0.25 (perm p<0.05) AND median per-unit s >= 0.05, at N4096 P=16 and N16384 P=16.
  - RESULT SC_LED16k (150 it, final/best): s0 -204.1/-137.1, s1 -171.7/-171.7. FAILED: extinction as at 4k (b/d 0/32722 by it 120); cost while alive 0.405 fwd. Ledger lineages closed.
  - RESULT LICENCE pre-check: FAILED. Licensed hidden (amp 1.0, no motor link): N4096 P16 Spearman -0.342 (p 0.975), median s -0.024; P64 -0.036 (p 0.66), median -0.019; N16384 P16 -0.231 (p 0.89), median -0.020. Side result: with hidden noise off, motor t-s +0.44-0.45 (vs +0.17-0.31 with hidden noise 0.1): hidden noise only contaminates motor credit.
  - SUMMARY of diagnostics: only motors and HNs wired directly to motors at high gain (holders g=1: s2 ~0.005, Spearman ~0.6) carry detectable credit. Indirect hidden HNs: none, at any group size, weight scale (0.03-0.3), licence count, or dopamine definition.
