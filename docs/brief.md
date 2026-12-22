# Brief (read this, not the history)

**Framework:** see CLAUDE.md. Shared policy (genome, P ~ 2k) trained by ES on the global reward;
HNs run it locally; it decides every change to the net; no per-HN credit; no backprop; learning
cost < 0.1x forward; N >> P; nothing forced.

**Game "Genome":** net regrown from a seed (17 sensors, 6 motors, ~16 hidden) every episode;
growth phase (not scored, HNs decide every K steps, staggered); scoring phase (frozen, forward
only); score = return - fixed cost per axon. Ops: EDIT_W, WIRE, CUT, SET_BIAS, DIVIDE, DIE, NOOP
(+ target + amount). Child starts with no axons. Neuron: x = tanh(sum w*input + bias), fan-in <= ~32.

**Yardstick (backprop, recorded):** BPTT hypernet arch +1081, MLP +1377 at 2.4M body steps.
**Success:** >= +1081 every seed, N >> P, cost < 0.1x fwd, within 24M body steps/seed.

**Lessons from the archive branch (claude/loving-shannon-g134h2):**
- One scalar dopamine cannot credit individual HNs: per-HN SNR ~ 0 at any N (many diagnostics).
- With base init (w 0.03, noise 0.1) hidden HNs were a noise bath; w 0.1 with low noise gave an
  informative hidden layer (hidden -> next-state ridge R2 0.14 vs sensors 0.11).
- Useful code there: ckpt.py (checkpoint/resume), fastk.py (numba CSR forward), the MuJoCo body
  wrapper in cheetah.py, baselines/ppo_cheetah.py.
- MuJoCo HalfCheetah: 17 obs, 6 actions, control step = 5 physics substeps (0.05 s).

**Status:** (updated by the main session)
- 2026-12-22: plan fixed; build of Genome + ES next.
- Design audit Genome+ES: PASS with conditions (only policy ops write the net; random/fixed child cell, nothing copied; CRN pairs identical but sign; dopamine EMA reset per episode, obs only; fixed seed, nothing carried over; c_axon fixed; scoring phase asserts no writes; caps fixed and printed; measured learning ratio (policy calls incl. obs + ES) / forward over whole episode < 0.1 -> P ~0.5-1k, K ~20-50).
- Backup batch 1 (researcher, not built): (1) morphogen field + body map: positions, child offset chosen by policy, SECRETE op, concentration/gradient obs; pre-check 2M steps 3 seeds vs base: +150 median or MI(wiring, motor id) >= 0.3 bits. (2) growth cone: WIRE scores 16 nearby candidates by public tags + activity correlation (obs only); pre-check head vs random choice >= +15% in 2/3 seeds. (3) cell-type state m (SET_STATE, parent's policy sets child m); pre-check type entropy >= 1 bit and m-reset cuts return >= 10%. Risks: (3) re-audit vs "nothing copied"; (2) correlation obs only; (1) I/O coordinates declared as body data.
- Build 988ec78 (evo_devo_net/genome/, train_genome.py): P=549, K=40, grid 16x1024 (cap 16,384; width flag), T_g 500, T_s 1000, ES 16 pairs. Cost FAILED as built: smoke ratio ~20 (empty net), forced 64k CONTROL timing 0.25-0.35 (target <0.1); 64k: ~240-290 steps/s. Reason: one WIRE per axon and ~12 decisions/HN vs only 1500 forward steps to amortize. Fix sent: bundle WIRE (<=8 axons/decision), QUIESCE op, score - c_dec*decisions; c_axon and c_dec 1e-5 (fixed).
- Screen 1 (1871e52, H16 W4096, 100 it = 4.8M steps): FAILED. s0 ret mean -8.9 max +0.7 N 57; s1 -6.0/+0.8 N 33. ES learned to stand still. Diagnostic (random policies, no learning): 0/24 nets had any sensor->motor path (I/O 8+ hops apart at R=2): game inert by construction (build geometry bug). With H=4 (I/O 3 rows apart, still needs a hidden HN between): 6/12 and 7/12 nets have paths. One clear-bug fix: rerun screen with --H 4 --W 16384 (same 65k cap).
- Screen 1b (H4 W16384, 100 it): FAILED. s0 ret mean -17.0 max +0.2 N 27; s1 -3.7/+1.2 N 23 (stands still). Landscape diagnostic (random policies, no learning, H4 W16384): scale 1: max +0.2, 0/64 >+50; scale 3: max +583.4, 6/64 >+50; scale 10: max +1049.0, 5/64 >+50. ES started in the inert region (scale 1, sigma 0.02). Fix (learner setting, not game rule): --init-scale flag.
- Screen 2 (init-scale; H4 W16384, 100 it, 4.8M steps): FAILED all 4. it0 -> it99 ret mean: A(3, sigma .1) s0 -104.5 -> -5.4, s1 -42.3 -> -0.2; B(10, .3) s0 +0.1 -> -0.2, s1 -5.8 -> -0.2. Best single perturbation: A_s1 +1181.6, B_s1 +1716.4, but ES collapsed to standing still (axons 0-4). ratio_cum 12-23 (tiny nets).
- Cause (diagnostic): stochastic development. Same random genome over 8 episode seeds: e.g. first +1049 -> mean -475 (min -1213, max +272). With deterministic development (argmax op/slot/dir, no amount noise): within-genome sd median 0.4 vs between-genome sd 178; best genomes mean +521/+498. Game rule: --det 1 (exploration lives only in the ES perturbation).
- Screen 3 (--det 1, H4 W16384, 100 it = 3200 episodes = 4.8M steps): FAILED, partial signal in 1 seed. it0 -> it99 ret mean (population): D3 s0 +0.1 -> -0.2 (axons 0, plateau); D3 s1 -28.8 -> +327.0 (best +367.8, max +826, N 52, axons 279, ratio_cum 1.31); D10 s0 +0.1 -> -0.2 (plateau); D10 s1 -3.1 -> -0.2 (reached +30.5 mean / +1040 max at it49, then lost it). Problems: (1) seed-0 start is a flat NOOP plateau (argmax never changes under sigma -> zero ES gradient); (2) N stays ~20-60, so N>>P (P=562) is far off: 500 growth steps x K=40 allows <=12 divisions per lineage and nothing in the score rewards size; (3) learned gaits are lost (ES instability on a piecewise-constant landscape).
- BUG found (fixed in b2487d3): at H=4 the seed hidden block overlapped rows 0 and H-1: 4/17 sensors and 4/6 motors became hidden. Screens 1b-3 (incl. the +327 seed) ran with broken I/O; their results are void as evidence for the base game.
- Follow-up batch (b2487d3; flags --elite, det=2, pools=1, multi_divide=1; audits PASS with conditions). Pre-checks (CONTROL): P2 det2 PASS (distinct returns 32/32 vs det1 1/32; within-genome sd median 4.63, 2/8 genomes sd > 500). P3 pools+multi_divide FAILED (N median 49, max 1232; 1/64 > +50; ratio 1.6 at N 1232; forced-64k timing at H4 0.123). P1 elite: untestable (D3_s1 config with fixed layout never got above +1; both arms identical). Next: screen det2 + elite (fixed layout), 2 seeds.
- Screen 4 (b2487d3, fixed layout, det2 + elite, H4 W16384, 100 it, 3400 episodes): FAILED all 4. centre it0 -> it99 (best): E3 s0 -80.4 -> -1.3 (+1.5); E3 s1 -1.5 -> 0.0 (+1.7); E10 s0 -0.7 -> -1.3 (+1.5); E10 s1 -91.0 -> 0.0 (+513.0). Final axons 0-8, N 23-39, ratio_cum 4.6-6.4. Same attractor as before: ES prunes the net to stand still (return ~0); flailing nets score very negative, so the perturbation-averaged objective favours a dead net. Follow-up batch used up: FAILED.
- Batch 2 (design audit PASS with conditions): (1) top-mu=4 ES + random-search start (best of 64 det2 genomes on the same 2 seeds; all episodes counted); (2) neuron x=tanh(sum w*in/sqrt(k)+b), motor = mean of weighted inputs, larger fixed motor fan-in cap, longer fixed T_g; (3) morphogen field (SECRETE, sparse stamp only) + type state m (child m = parent's policy output at DIVIDE) + tag-keyed bundled WIRE (public tags only). All: success only if ratio_cum < 0.1 at N >> P.
- Batch 2 item 1 (9b1bb87, --top-mu, --rs-init) pre-check FAILED (needs centre >= +300 and axons >= 50 at it14 in both seeds). centre/axons it14: A(top-mu 4) s0 516.9/95, s1 1290.7/18; B(ref) s0 687.9/102, s1 -9.6/13. ratio_cum 2.1-2.6, N 25-38. Note: rs-init seed-1 genome scored +2215.6 min on its 2 seeds with 22 axons, N 26 (fragile: ~-106 on other seeds); not N>>P, not cost-valid. Dropped. Next: item 2 (averaging neuron, pooled motors, longer T_g).
