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
