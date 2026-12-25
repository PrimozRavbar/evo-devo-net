# Tasks hard for backprop (researcher, 2026-12-25)
Goal (USER): a set of ES genomes that grow large-N recurrent nets beating BPTT/PPO on tasks hard for backprop.
Network: arxiv.org, ar5iv, ai.rug.nl unreachable from this session (DNS); numbers come from search snippets.
"(mem)" = from memory, not re-verified. No checks were run this round (CPU load ~14); the 1-min checks below
reuse scratchpad scripts chk/chk.py and chk5/c5.py (ESN tanh + ridge vs GRU BPTT, Adam 3e-3, batch 128).

## Main point
Two kinds of "hard for backprop":
 (K1) tuned random/fixed-dynamics nets ALREADY beat BPTT (copy at T>=500, psMNIST, chaotic free-run, NARMA-30).
     A grown net that only matches a tuned ESN of the same N already beats BPTT here, at ridge-readout cost.
     Our grown nets do reach ESN level (G1 NARMA 0.080 best, A-MG 1007 vs ESN420 1160), so these are the
     fastest route to "beats backprop". Honest claim: grown >= tuned random >= BPTT, at lower cost.
 (K2) BPTT beats random but needs long training / large units (ICL, Dyck, parity, assoc recall). Development
     has to ADD structure (gating, binding); so far it has not.
 (K3) ES-specific edge: delayed credit (ES fitness is invariant to the delay between action and reward,
     Salimans 2017); chaotic unrolls where gradients explode (Mikhaeil 2022; Metz 2021; PES, Vicol 2021).
Rank = (backprop gap) x (N helps) x (CPU cheap). Cheetah calibration: every check below is information only
(graded score vs N and vs GRU); cheetah (random genomes +2215, graded) would pass all of them; none gates.

## Catalogue (ranked)
1. Chaotic free-run forecast, MG17 -> Kuramoto-Sivashinsky (K1+K3). Def: teacher-forced fit, then autonomous
   run; metric valid prediction time (vpt). BPTT: loss gradients of chaotic RNNs always diverge (Mikhaeil,
   Monfared, Durstewitz NeurIPS 2022, https://arxiv.org/abs/2110.07238); full-state RC beats BPTT LSTM/GRU on
   Lorenz-96 and KS (Vlachas et al. 2020, https://arxiv.org/abs/1910.05266); ESN 2400x prior MG error (Jaeger &
   Haas 2004). N helps: OURS ESN vpt_inst N100 619 / N300 1110 / N1000 1563. CPU: harness exists, ms/eval.
   Missing: a GRU-BPTT free-run number on our harness. 1-min check: GRU-64 teacher-forced 3000 steps, vpt_inst on
   the same test split; expect < ESN N300. Then KS (L=22, 64 dims, numpy ETDRK4) where N must be large.
2. Copy / delayed recall, T = 200-1000 (K1). Def: 10 symbols of 8 types, T blanks, recall. LSTM 12% acc at
   T>=500 vs expRNN 100% at T=1000 (Kerg et al. 2020 table, https://arxiv.org/abs/2006.09471); LSTM/GRU stay at
   baseline 10 log8/(T+20) (uRNN https://arxiv.org/abs/1511.06464; scoRNN 2.040 vs 0.002 x1e-2 at T=1000).
   N helps by theory: linear memory capacity <= N, so need N >~ 10*T*bits/precision. CPU: T=500 x N=1000 sparse,
   ~1 s per 1000 episodes. 1-min check: ESN (orthogonal, rho 1, leak 1) N 500/2000 at T=100/300 vs GRU-64
   3000 steps. Grown nets must form delay lines/rings: structure, not tuning.
3. Delayed-credit T-maze / key-to-door, regime B (K3). Def: cue at t=0, corridor L, choose at end (passive =
   memory; active = must act early to see cue, credit gap L). Transformers solve passive to L=1500, but active
   credit assignment degrades severely at L>=250 and Transformers give no credit-assignment gain over LSTM (Ni
   et al. NeurIPS 2023, https://arxiv.org/abs/2307.03864); in Key-to-Door all non-TVT agents fail to fetch the
   key (Hung et al. Nat Commun 2019, https://pmc.ncbi.nlm.nih.gov/articles/PMC6864102). ES is delay-blind.
   N helps: hold cue for L steps (needs slow modes / attractors). CPU: numpy, us/step. 1-min check: PPO-GRU vs
   ESN+PPO readout at L 50/250 (info), plus ES-direct small RNN at L 250 (CONTROL) to show the ES edge.
4. Adding problem T = 750-1000 (K1/K2). LSTM and IRNN fail to beat MSE 0.167 at T=1000 (IndRNN,
   https://arxiv.org/abs/1803.04831); uRNN at T=750 does not reach ~0. Needs product (mark x value) then
   integration: gated multiplicative memory, so random ESN likely partial. CPU cheap. 1-min check: ESN N 500/2000
   (leak grid incl. 0.01) at T 200/750 vs GRU-64 3000 steps.
5. psMNIST (K1). LSTM 89.86% vs LMU 97.15% with FIXED memory dynamics (Voelker 2019,
   https://proceedings.neurips.cc/paper_files/paper/2019/file/952285b9b7e7a1be5aa7849f32ffff05-Paper.pdf);
   ESN 94.7% stacked, >95% single N500 (SpaRCe, https://arxiv.org/abs/1912.08124). OURS ESN N500 0.568 / N2000
   0.596 (our readout/fit set is weak: SpaRCe gets >0.95 at N500, so fix our ESN first). CPU: 784 steps x 60k,
   ~minutes per N=500 feature pass. N helps weakly.
6. NARMA-30 (K1). ESN good, fully trained RNNs struggle (review, https://arxiv.org/abs/2504.11757); no clean
   LSTM number found. In hand (NARMA-10 harness); N helps. 1-min check: ESN N 300/1000 vs GRU-64 on NARMA-30.
7. Trace patterning (online prediction, K2/K3). Rafiee et al. 2022 (https://arxiv.org/abs/2011.04590): LSTM/GRU
   with T-BPTT and RTRL fail except ISI ~10. Regime B / A. CPU trivial. Check: ESN vs GRU at ISI 10/30.
8. POPGym RepeatPreviousHard / AutoencodeHard (K2). All models ~ random on AutoencodeHard (GRU ~-0.48 vs random
   ~-0.50); only SHM learns RepeatPrevious M/H (https://arxiv.org/abs/2410.10132); frozen recurrent nets
   competitive across POMDPs (https://arxiv.org/abs/2610.13197). CPU: PPO, slow. Our Autoencode Easy: random
   N900 0.385, grown <= 0.37 -> low priority.
9. SHD spiking (K2). LSTM 85.7% (89.0 journal), RSNN BPTT 71.4% (Cramer et al., https://arxiv.org/abs/1910.07407),
   learned delays 93.2% (https://arxiv.org/abs/2501.07331). Data host blocked earlier.
10. ICL regression d2 / d10 (K2, in hand): random N200 0.79 / N2000 0.28 / GRU 0.018 (d2); d10 random ~1.0,
   GRU-128 0.46. Biggest K2 gap, but grown nets have not added binding.
11. Associative retrieval (Ba 2016, https://arxiv.org/abs/1610.06258): LSTM-20 ~61% error, LSTM-50 ~2% (mem);
   LN-LSTM 21% acc on the hard setting vs FW-LSTM 100% (https://arxiv.org/abs/1804.06511). OURS: GRU no better
   than random in 5000 steps. Regime B (in-episode synapse edits).
12. Mod-Cog int/seq, continual (loss of plasticity, Dohare Nature 2024), Memory Maze (IMPALA 27.7 at 400M steps,
   https://arxiv.org/abs/2210.13383): rejected for now (CPU or no random-vs-BPTT number).
Precedent for regime A: EVOLINO (evolved hidden RNN + pseudo-inverse linear readout) beat gradient LSTM on
superimposed sines, a^n b^n c^n and Mackey-Glass (https://www.ijcai.org/proceedings/2005/184). Evolving
Connectivity (ES over connection probabilities) beats surrogate-gradient RSNNs (https://arxiv.org/abs/2305.17650).

## Recommendation
Suite for a genome SET: {MG/KS free-run, copy T300, NARMA-30} (K1: beat BPTT if grown >= ESN) + {T-maze L250}
(K3: ES edge) + ICL d2 (K2 stretch). Score each vs tuned ESN at the same N and vs GRU-BPTT at matched params
and matched wall-clock. First jobs: GRU numbers on MG vpt and copy T300 (both 1 min each).
