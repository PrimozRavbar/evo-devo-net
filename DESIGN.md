# evo-devo-net: design (v1)

A multi-agent system where **each agent is a hyper-neuron**. The agents grow a network
of themselves, and that network has to solve a task. All agents share one actor-critic
network and are trained with **MAPPO**. Agents compete with each other, but the reward stays
tied to a global objective.

## 1. Agents and layout

- **N = 32 agents**, one node each: 3 **input** agents, 1 **output** agent and 28 **hidden** agents.
- **Positions** are random in the unit square and **re-drawn every episode**.
  - `role_placement="strips"` (default): input agents sit in a left strip (x ≤ 0.15), the output
    agent in a right strip (x ≥ 0.85), and hidden agents anywhere. Signals have to cross the
    square, so every episode is about as hard as any other and the wiring cost always matters.
  - `role_placement="random"`: roles go anywhere. Use it to test generalization.
- Agent indices are fixed (inputs first, then the output, then hidden), but **the policy never
  sees an index**. It sees only features (role, positions, connections, activations).

## 2. Episode = growth phase (Option 1, "growth cone")

An episode has **T growth steps** (`growth_steps`, default 16). At every step **all agents act
at once**. One action has three parts:

| Part | Type | Meaning |
|---|---|---|
| operation | categorical | `set weight` · `set bias` · `prune` · `no-op` |
| target j | categorical over all N agents, by **scoring each candidate** | the axon's target (for set weight / prune) |
| value | Gaussian u, value = w_max·tanh(u) | the weight (set weight) or the agent's own bias (set bias) |

Rules:
- `set weight` on an existing connection i→j overwrites its weight. On a new one it uses one of
  i's outgoing slots and one of j's incoming slots.
- **Budgets:** at most `max_out` outgoing (4) and at most `max_in` incoming (4) connections per agent.
- **Competition for slots:** when more agents request new connections to j than j has free
  slots, a random priority decides the winners. The others' requests fail.
- Inputs are held at the input bits, so nothing can connect *into* an input and inputs have no bias.
- **Any topology**, cycles and self-loops included.
- Invalid actions are masked out of the policy.

The choice of target doesn't depend on agent IDs. Each candidate j is described *relative to the
acting agent i*: dx, dy, distance, j's role, the weights i→j and j→i, j's in- and out-degree and
whether j is full, self-flag, and **j's activation pattern** over the task inputs. A small shared
MLP scores every candidate. This works for any N.

> Change from the discussion: "no-op" is an operation, not an extra target candidate. It does
> the same job without a second way to express it.

## 3. What the grown network computes

The network runs for **S synchronous steps** (`prop_steps`, default 10):

    x_j ← tanh( Σ_i W_ij · x_i + b_j )        input agents held at the input bits (±1)

The output agent is read at step S. Cycles are fine because tanh keeps values bounded.

Tasks live in `tasks.py` (a `Task` gives the number of input and output agents, how to run the
network, the score, the lifetime-learning loss, and the per-agent correlation features).

**Boolean tasks** are functions of the 3 input bits, all balanced: `copy` (bit 0), `xor` (bits 0, 1),
`majority3` and `parity3`. Training starts with the easy ones.

**`forage` (closed loop, the "animal").** The grown network is an animal's brain in the unit square.
Food is a Gaussian concentration field c(p) = exp(−|p − food|²/2σ²) (σ = 0.25). Each of 8 trials draws
a new food position, start position and heading.

- **Sensors (default `sensor_mode="local"`):** 5 input agents form a tiny patch at the body
  (spacing 0.003), each reporting the level tanh(1 + log c / 3). The patch is too small to sense
  direction: one move (0.05) changes a reading about 15× more than it varies across the patch.
  **The animal has to infer the gradient from its own movement,** by comparing readings over time.
  With `local_phasic=K`, the last K patch sensors adapt like real chemoreceptors: they report
  the change since the last step, tanh(2·Δlog c).
- **Moves (default `motor_frame="ego"`):** 9 output agents stand for 8 directions *relative to
  the heading* (forward, forward-left, left, back-left, back, back-right, right, forward-right)
  plus stay. The heading follows the actual movement. With world-frame moves, "keep going while
  food increases" would need a remembered compass heading. With body-relative moves, it is a forward bias.
- **Loop:** for 30 world steps, clamp the sensors, run the network for **1** step (its state persists
  across world steps, so a hidden agent holds the previous reading), take softmax(β·outputs) (β = 5) as a soft
  move choice, and step 0.05 along the expected direction.
- **Score:** mean food concentration over the trajectory minus the concentration at the start (an
  animal that stands still scores 0). acc = the fraction of trials that end within 0.1 of the food.
  The soft choice keeps the trajectory differentiable, so lifetime learning and gradient features
  backprop through the closed loop.

Hand-built references (held-out trials):

| Network | Score | Found |
|---|---|---|
| stand still / empty | 0 | 2% |
| straight line (forward bias) | −0.05 | 2% |
| tonic, time comparison: hidden h ← s (w 1); turn-left ← −10·s + 12.5·h; forward bias 1 | 0.17–0.19 | 6% |
| phasic sensor → turn left (w −5), forward bias 1 | 0.03 | 1% |
| the same + 20 learning steps (lr 0.5) | 0.26 | 45% |

The tonic circuit is a knife edge: it subtracts two nearly equal signals with gain 10, so
weight changes of 0.2 break it. That's why lifetime learning used to destroy it (0.20 → 0) and why
it needs `w_max` ≈ 10. The older compass sensors (`sensor_mode="weber"` or `"absolute"`, offset 0.08,
`motor_frame="world"`) are still available. There, hand-built chemotaxis scores 0.43 (weber) / 0.37
(absolute).

## 4. Rewards: mixed cooperation and competition

- **Task score** (smooth, in [-1, 1]): `score = mean_p( y_p · out_p )`. A constant output scores 0.
  Accuracy (sign of the output) is logged too.
- **Global objective:** `G = score − c · Σ_ij |w_ij| · dist_ij`. This is wiring economy: strong,
  long axons cost more.
- **Difference reward:** `D_i = G − G(network without agent i)`. Removing agent i means removing
  its connections and bias and silencing it. That covers its wiring cost as well, so `D_i` equals
  i's contribution to the task minus its own wiring. All N ablations are one batched forward pass.
- **Agent reward:** `r_i = α·G + (1−α)·D_i`, with α = 1 for pure cooperation, 0 for competing for credit.
- **Dense, potential-based** (`dense_reward=True`): every step pays the *change* in G and in D_i.
  Over an episode the rewards add up to the final G and D_i, so the optimal policy is unchanged
  and agents get feedback at every step.

There are two sources of competition, both aligned with G:
1. **Competing for credit (D_i):** a redundant agent earns about nothing, and wiring that
   doesn't help costs it directly.
2. **Competing for resources:** limited outgoing budgets and limited, contested incoming slots.

## 5. Model: one shared actor-critic network (`model.py`)

- **Trunk:** a 2-layer MLP encoder (width 256) of the agent's own local observation: role,
  position, degrees, bias, time, current G and score, its own D_i, its activation pattern, and
  the target pattern. With `use_gru` (`--gru`) a **GRUCell (512)** sits on top of the encoder. Each
agent's hidden state is carried through the 16 growth steps (stored in the rollout, so PPO
re-evaluates every step with the hidden state it acted with; no BPTT through growth). Every later
layer then reads the 512-dim state. Off by default.
- **Actor heads:** the candidate scorer gives, for every j, [logit_set, logit_prune, weight mean].
  The op head uses the trunk plus mean- and max-pooled candidate features. The bias head gives
  the bias mean. A learned log-std is used for the weight and for the bias.
- **Critic: centralized** (this is what makes it MAPPO rather than IPPO). It takes the trunk
  features plus an embedding of the global state: a permutation-invariant node encoder with one
  round of weighted message passing along the connections, mean- and max-pooled, plus G and t.
  It has **two value heads, V_G and V_D**.
- Parameters are shared across all agents. Agents behave differently because of their own observations.

## 6. Training: MAPPO (`mappo.py`)

- `n_envs` environments run in parallel as **batched torch tensors**, B × N agents. One rollout
  is one episode per environment.
- GAE runs separately for G and for D, and the advantages are mixed:
  `A = α·A_G + (1−α)·A_D`, then normalized. α is applied only to advantages, so it can change
  during training without retraining the critic.
- Clipped PPO objective, value loss on both heads, entropy bonus (operation + target + Gaussian),
  gradient clipping, Adam.
- **Device:** always CPU. CUDA only when asked for (`use_cuda=True`, `--cuda`, or `USE_CUDA = True` in the notebook) and available.

## 7. Additions made during tuning

Each of these was added to fix a specific problem found in training. All are config options.

| Option (default) | What it does | Why it was added |
|---|---|---|
| target correlation `corr` (always on) | Each agent and candidate exposes mean(act·y), how well its activity matches the target | Otherwise the policy first has to learn a dot product before it can tell which signals are useful |
| residual correlation `rescorr` (always on) | Correlation of an agent's centered activity with the remaining error, y − output (the idea behind cascade-correlation) | Hidden agents can see whether they could fix what the network still gets wrong |
| `n_markers` (4) | Random identity features per agent, re-drawn each episode, seen by the agent and by others when it's a candidate | Breaks symmetry: with a shared policy and similar observations, all hidden agents did the same thing (every one became an OR unit) |
| `mean_bound` (2.5), `log_std_range` | Bounds the pre-tanh Gaussian mean and the log-std | The weight distribution collapsed to "+3 always", so negative weights were never sampled |
| `grad_features` (on) | Agents sense dScore/dw for each existing or potential axon, and dScore/db, by backprop through the S steps | A local error signal, like neuromodulation. Weak when units are saturated |
| `signal_dim` (0 = off), `signal_rounds` | Learned signaling: each agent emits a message, which travels along axons in both directions and as a broadcast. Candidates show their message to the agents scoring them. Fully differentiable | Agents can tell each other what they compute, like guidance cues in development |
| `learn_steps` (0 = off), `learn_lr` | **Lifetime learning (Baldwin effect):** after growth, the network's existing weights and biases get K gradient steps before G is measured. Topology never changes during learning, and each ablated network learns separately, so D_i stays exact | The decisive fix for xor; see below |
| `dense_D` (on); `--sparse-D` | With lifetime learning, the exact learned D_i is computed only at the episode end. During growth, each agent gets its **own wiring cost** (its incoming and outgoing axons) as a per-step potential, so rewards still add up to exactly the final D_i | About 4× faster rollouts with 32 agents (ablated networks learn only once per episode) |
| `agent_subsample` (0 = all) | The PPO update uses a random subset of agents per environment (only without signaling, where each agent's action depends only on its own rows) | The update is O(N²) in candidates and is the bottleneck with 32 agents |
| `init_from` / `curriculum.run_curriculum` | Start from a checkpoint, or chain stages with different settings | The policy doesn't depend on N, so learning with 8 agents and moving to 32 works (see below) |

## 8. Findings so far

1. **The learning code works.** copy with 8 agents is solved in about 20 iterations (97% of games).
2. **Training with 32 agents from scratch is slow**, because with 28 hidden agents wiring at
   random, the one useful connection is rarely found (6% of random episodes). **A curriculum over
   agent count fixes it:** a policy trained with 8 agents solves copy in 88% of 32-agent games
   with no extra training.
3. **xor without lifetime learning is stuck at 75% accuracy.** Agents build several redundant OR
   units, so turning one into an AND detector changes nothing and earns nothing. Escaping needs
   several agents to change exact weights at once. Markers, bounded weights, gradient sensing,
   wiring cost (which either collapses the network or ends at the same plateau), α and entropy
   all failed to escape it.
4. **Lifetime learning breaks the trap.** Development builds the structure and learning tunes it.
   xor with 8 agents, `learn_steps=20`, cost 0.002, 200 iterations. Fraction of games solved exactly:

   Mean over the last 20 iterations, 4 seeds each (fraction solved / G):

   | α | seed 0 | seed 1 | seed 2 | seed 3 | **mean** |
   |---|---|---|---|---|---|
   | 0 (pure competition, D_i) | 0.20 / 0.44 | 0.11 / 0.38 | 0.50 / 0.61 | 0.45 / 0.59 | **0.32 / 0.51** |
   | 0.5 (mixed) | 0.65 / 0.72 | 0.24 / 0.47 | 0.13 / 0.38 | 0.55 / 0.63 | **0.40 / 0.55** |
   | 1 (pure cooperation, G) | 0.29 / 0.48 | 0.81 / 0.76 | 0.12 / 0.41 | 0.17 / 0.42 | **0.35 / 0.52** |

   The mixed setting has the best average, but **seed-to-seed variance is far larger than the
   differences between α values**, so 200 iterations can't separate them. Needed: longer runs,
   more seeds, or lower-variance training (for example, larger batches).
5. **parity3** (8 agents, α = 0.5, same settings): 73% of games solved exactly and 93% accuracy
   after 300 iterations. Moving it to more agents works less well than it did for copy: with no
   extra training, 9% solved with 16 agents and 3% with 32, because the policy keeps wiring as
   heavily as with 8 agents and floods the network. Fine-tuning with 16 agents recovers: 42% solved
   after 80 iterations, still rising.

6. **Scaling to 32 agents is the open problem.** Starting from the 8-agent policies and using
   lifetime learning with sparse D_i:
   - xor (cost 0.002): 10–30% of games solved after 150 iterations, fluctuating, against 69% with 8 agents.
   - parity3 (8 → 16 → 32 agents): 50% solved with 16 agents; with 32 agents (cost 0.006), 2–8% solved after 150 iterations.
   - **Tragedy of the commons over input slots:** with 32 agents, almost every incoming slot is taken
     (about 110 connections). When one agent prunes, another fills the slot at once, so the total
     wiring cost doesn't fall even at high cost. The first version of sparse D_i made this worse,
     because during growth each agent felt wiring cost only through the shared G. **Giving each
     agent its own wiring cost as a per-step potential fixed the direction:** at cost 0.006,
     connections fell from 109 to about 75 and pruning rose from 8% to 14–16% of actions. Task
     performance hasn't caught up yet.
   - Training is slow on CPU (about 13 s per iteration with 32 agents). More iterations, a GPU,
     `agent_subsample`, or a gentler step (8 → 16 → 24 → 32 agents) are the obvious next things to try.

7. **A gentler curriculum, 8 → 16 → 32, works much better** (with sparse D_i and
   `agent_subsample=8`, about 2.5 s/iteration with 16 agents and 7 s with 32):
   - xor: 45–53% solved with 16 agents after 150 iterations, then **41% with 32 agents**
     (mean of the last 10 iterations), against 16% for a direct 8 → 32 jump.
   - parity3: 45% solved with 16 agents. Going to 32 agents needs a **lower learning rate**:
     about 3% at lr 1e-3 (the policy drifts and entropy rises), **20–25% at 3e-4**, and 15–19% at
     1e-4 (with steady pruning, 106 → 80 connections).
   - Lifetime learning isn't the limit for parity with 32 agents: 60 instead of 20 learning steps
     raises the average score (0.40 → 0.52) but not the fraction solved.
8. **Signaling** (xor, 8 agents, 4 seeds, `signal_dim=4`): 35% solved and G 0.52, against 40% and
   0.55 without it. No benefit on this task, which is probably too simple to need communication.
9. **Migration** (`--allow-move`; xor, 8 agents, cost 0.006, 1 seed): 64% solved and
   G 0.62, against 59% and 0.59 without movement. Agents use "move" in about 9% of actions, but
   wiring cost didn't fall (0.094 vs 0.091), so they don't yet use movement to shorten axons.
   Inconclusive.
10. **Foraging: the policy overfit the scored trials.** In the first version, each episode drew 8
    food/start trials once, and every observation (activity, G, D, dScore/dbias) came from those same
    trials. The policy learned to grow **no connections at all** and to set the 9 motor biases
    so the animal drifted toward that episode's food on average: score +0.08, without sensing
    anything. Lifetime learning made it worse, since it also trained on the scored trials. Fix
    (`Task.fresh_trials`): forage draws new trials at **every** evaluation, and lifetime learning
    uses a separate set of **experience trials**. The network is always scored on trials it has
    never seen. Now a bias-only drift scores −0.04 to −0.07, hand-built chemotaxis +0.37, and random dense
    sensor→motor wiring improves from −0.01 to +0.09 (20 learning steps, lr 2) and +0.13 (40 steps) on held-out trials,
    so learning generalizes. Learning that is too weak (10 steps, lr 0.5) gives only +0.03, which is not enough
    to make wiring worth its cost. Training runs use 20 steps at lr 2.
11. **Lifetime learning keeps the best weights.** Gradient steps through 30 closed-loop world steps
    can overshoot badly on sharp landscapes: 5 steps at lr 0.1 took the tonic forager from 0.20 to
    0.00 on its own experience trials. Each network now keeps the best weights it saw on its experience
    trials (this costs one extra forward pass), so learning never makes it worse there.
12. **Sensing design decides learnability** (compass sensors, before the switch to local sensing). With 2c − 1 sensors, one
    sensor→motor axon is mostly a constant bias (the sensors read ≈ −1 away from food), and every
    run collapsed to an empty network. With adapting (Weber) compass sensors, one correct axon is
    worth 0.11, and the learning runs held 25 connections and reached 0.07 (11% found) by iteration 100. Local
    sensing (the default now, at the user's request) is harder again; see 13.
13. **The agents grew a run-and-tumble forager (local sensing, 2 phasic sensors, no wiring cost).**
    16 agents, α = 0.5, lr 1e-3, `--sparse-D --agent-subsample 8`, w_max 10, 20 learning steps at lr 0.5,
    450 iterations. The run sits near 0 for ~250 iterations, then takes off as the policy turns sparse
    (no-op share 0.8, 4–7 connections): G 0.20, 38% of trials end at the food (the logged values are
    held-out trials). The trained policy is `checkpoints/forage_phasic16.pt`. Re-evaluated on 64
    fresh layouts (sampled actions): score 0.20 ± 0.02, found 34%.
    - **What it grows:** a phasic sensor (nodes 3, 4) → strong positive axons (w ≈ 7–10) onto the
      forward, forward-left and forward-right outputs. When the concentration rises, the animal runs
      straight. When it falls, the forward votes drop and the move spreads over left, back and right:
      it turns. This is bacterial chemotaxis (klinokinesis), and the paths curve around and into the food
      (`docs/forage_paths.png`).
    - **Ablations:** without the phasic sensors, the score is 0.00. Without the tonic sensors, it is 0.20
      (unchanged). The animal infers the gradient only from how its readings change as it moves.
    - **Innate rather than learned:** with lifetime learning switched off, the grown network still scores 0.18
      of 0.20.
    - **Variance between seeds:** 2 of 3 seeds reach G ≈ 0.2. Seed 2 took off at iteration ~280 and ended at
      0.17–0.20 (27–38% found). Seed 0 reached 0.08–0.10 (15% found) by iteration 450, with the same motif still forming.
    - **Tonic only (open):** the network must compare readings itself with a hidden memory agent. A run from
      scratch stayed at 0 for 320 iterations. A run started from the phasic policy stayed at 0 for 450 iterations: its motif
      (sensor → forward) gives only a constant forward bias with tonic sensors, and the policy found no memory circuit.
    - **Wiring cost:** at cost 0.0006, runs pruned to 2–5 connections before finding the motif and stalled
      near 0.05. At cost 0, the runs keep enough connections to explore, and the policy prunes them anyway once
      the motif is found.
    - **Deterministic play** (argmax op) is mostly no-op and grows almost nothing. Evaluate by sampling,
      as in training.

## 9. Files

```
evo_devo_net/config.py   dataclass configs + device selection
evo_devo_net/env.py      batched growth environment, G and D_i, lifetime learning, migration
evo_devo_net/tasks.py    Boolean tasks and the foraging task
evo_devo_net/model.py    shared actor-critic
evo_devo_net/mappo.py    rollouts, GAE, PPO update, training loop
evo_devo_net/viz.py      training curves, network drawing, truth table, foraging paths
evo_devo_net/curriculum.py   multi-stage training (e.g. 8 agents, then 32)
train.py                 command-line training (writes runs/<name>/{config.json,log.csv,model.pt})
notebooks/colab_demo.ipynb   run everything in Colab
tests/test_env.py        environment and model checks
```

## 10. Milestones

1. ✅ Environment, tests, MAPPO with a feedforward trunk.
2. ✅ copy, xor and parity3 with 8 agents (with lifetime learning); ⏳ 32 agents: xor 41% and parity3 about 22% via 8 → 16 → 32.
3. Experiments sweeping α (1, 0.5, 0): compare final G and network structure.
4. ✅ GRU trunk (`--gru`).
5. Option 2: the agent *is* the neuron's transfer function at run time.
6. Agents that change during the run: die, divide, specialize.
7. ✅ **Migration** (`--allow-move`, now merged): a "move" operation (small 2D step) so agents can move closer to partners and cut
   wiring cost, guided by other agents' signals (like chemotaxis).
8. ✅ **Sequential task, a foraging "animal"**, learned with 2 phasic sensors (finding 13); tonic-only is still open. The grown network controls an animal in a 2D world
   with food spread as a Gaussian concentration field. A small patch of input agents senses the
   local food concentration. The outputs are 8 movement directions plus "stay". The task reward
   is food eaten over an episode. This replaces fixed Boolean functions with a closed loop,
   which makes the recurrent (cyclic) structure useful.

---

# Phase 2: many hyper-neurons (`evo_devo_net/scale/`, `train_scale.py`)

Goal: a high N with one shared actor-critic. Agents stay selfish; the ultimate objective is food.
Phase 1 cost grew as O(N³) (difference rewards = N+1 reruns of an N×N network, ×40 with lifetime
learning; N² candidates per step). Measured per growth episode: 19.5 s at N = 128 for one exact-D
evaluation with learning. Phase 2 removes every O(N²) and O(N³) part.

## P2.1 What changed

| | Phase 1 | Phase 2 |
|---|---|---|
| partners an agent may choose | all N | K = k_near nearest (self included) + k_far random, re-drawn per episode |
| connections per agent | 4 out / 4 in | **16 out / 16 in** |
| network | dense N×N | sparse along candidate slots (gather / index_add) |
| per-agent credit | D_i = G − G(without i): N+1 runs | **market** (one backward sweep along the axons) |
| connection terms | wiring cost \|w\|·distance | **axon fee** per outgoing axon, paid to the target (transfer) or lost (sink); optional length cost |
| lifetime learning | yes, every step | **once per episode**, at the final growth step (P2.4) |
| body | 5-sensor patch (optionally phasic) | **ring of 8 level sensors fixed to the body**, radius 0.02; 9 ego moves |
| observations | N² gradient and correlation features | K candidates per agent: geometry, roles, body meaning ("port"), degrees, activity, credit, correlation, dG/dw |
| critic | message passing over all nodes | own features + pooled env summary (mean, max) + globals |
| update | all agents | 64 random agents per env are stored (actions depend only on own observation: unbiased) |

Cost per iteration at N = 512 with 16 envs: about 10 s on 4 CPU threads (phase 1 at N = 16: about 25 s).
One network evaluation (simulation + gradients + market): 0.5 s at N = 512, 1.1 s at N = 1024.

## P2.2 Reward

profit_i = market income kept_i − axon_fee·(outgoing axons) + axon_fee·(incoming axons, transfer mode) − length cost_i

r_i = potential-based change of α·G and (1−α)·profit_i over the growth steps, where G = food score − fees
that leave the system. The two advantages are normalized separately, then mixed with α = 0.5.
The fee ramps from 0 (iteration 50) to its full value (iteration 150): in phase 1 a connection cost from
the start made agents prune before they found a working circuit.

**Market.** Each world step, every motor is paid step·p_o·(food gradient · its direction) (its vote's share
of the food gain), weighted by the number of later steps that profit from the move. Every neuron passes
market_pass = 0.8 of its income to its suppliers, split by |input| share, one network step back in time
(the network runs one step per world step, so payments travel back through time and around loops).
Sensors keep all they receive. The sum of all credit equals the sum paid to the motors.

## P2.3 Findings

1. **The level-sensor ring is easy for a hand-built circuit.** Tropotaxis (left − right → forward-left,
   right − left → forward-right, back − front → left, forward drive):

   | sensor radius | score (w ≤ 10) | found | score (w = 40) | found |
   |---|---|---|---|---|
   | 0.01 | 0.27 | 9% | 0.42 | 29% |
   | 0.02 | 0.35 | 26% | 0.48 | 74% |
   | 0.05 | 0.44 | 43% | 0.51 | 100% |

   Straight ahead scores −0.07. (Phase 1's best forager: 0.20.)
2. **Cheap credit rules disagree with exact ablation on this circuit** (exact D used here only as an offline
   yardstick, never in training):

   | agent | exact D | first-order (dG/dgate) | market, signed shares | market, \|input\| shares |
   |---|---|---|---|---|
   | left sensor | +0.35 | +2.54 | +0.03 | +0.04 |
   | right sensor | +0.34 | −2.48 | −0.03 | +0.04 |
   | forward motor | +0.12 | +0.04 | +0.34 | +0.34 |
   | forward-left motor | +0.24 | +0.05 | +0.09 | +0.02 |

   - Left and right sensors push in opposite directions (the circuit compares them), so any gradient or
     signed-share rule credits them with opposite signs, even though removing either breaks the circuit.
     |input| shares fix the signs.
   - The forward motor keeps most of the market income: it earns because the animal faces the food,
     and the heading is body state that no neuron owns, so the market cannot pay the steering that set it.
     Two motor-pay variants (counterfactual vote removal; paying for the heading's alignment) made it
     worse: removing the dominant vote for one step leaves a few small votes pointing anywhere.
   - Decision: no D in training at all (too costly); market with |input| shares plus axon fees, with the
     shared G term carrying cooperation.
3. **Nothing learned the ring forager without D and without lifetime learning** (N = 32 unless noted; 400
   iterations; G stays at 0 ± 0.01, found ≈ chance):

   | variant | what happened |
   |---|---|
   | market + fee, strips, N = 512 | no income reached anyone; once the fee arrived agents pruned everything (0.1 axons/agent) |
   | market, N = 32, with / without fee | flat; with the fee, axons collapse |
   | motors vote with their drive (`motor_readout="linear"`) | makes a one-rule circuit possible: every sensor → the motor pointing the same way, w = 3, scores 0.16 (a single matched pair 0.13; the best single axon only 0.02). Training still flat |
   | fixed reward trials per episode, shared by all envs | removes evaluation noise from the rewards; still flat |
   | quiet start (zero-mean, small weights) | random motor biases of ±4 had fixed the vote: adding the correct axons gained +0.001 ± 0.003; at 1/10 of the random scale +0.033 ± 0.011. Training still flat |
   | α = 1 (shared food score only), 2 seeds | flat |
   | first-order "price" of an edit (dG/dw × Δw) | predictions off by >10× through the 30-step closed loop; dropped |
   | sequential actors: 1 or 4 agents edit per step, each paid ΔG (exact per-edit credit, no extra cost) | flat at iteration 200 |

   - **The market rewards parasites.** With |input| shares, any agent that feeds a paid neuron takes a cut, so
     agents wired into the motors (89 axons into 9 motors after 400 iterations, from 20) and drowned the
     sensors. A possible fix is that buyers choose their suppliers (receivers may drop incoming axons).
   - **The pipeline itself learns:** with a stand-in reward (+1 per matched sensor → motor axon), matched
     axons went from 0.6 to 5 per env in 40 iterations.
   - **Conclusion:** the hard part is the search, not the credit or N. A policy that edits one axon at a time,
     judged only by 30 steps of closed-loop behaviour, must find circuits where several axons are right
     together; lifetime learning bridged this in phase 1.

## P2.4 Option 1: structure by selfish agents, weights by lifetime learning

The agents still grow the network selfishly (market income + axon fees, potential-based rewards). Three changes:

1. **Lifetime learning once per episode.** At the final growth step the grown network learns
   (`learn_steps` = 20 Adam steps, lr 0.1 decaying to 0, `learn_trials` = 32 fresh experience trials per
   step). It learns only on existing axons and non-sensor biases and never adds or removes an axon (a Baldwin
   effect: the agents are paid for structure that learns well). The learned network is then scored on the
   episode's fixed reward trials. Cost: one learning run per episode instead of phase 1's run per step and
   per agent. **The gradient is cut at the body** (`learn_cut_body`): position and heading are detached
   each world step, so each step's food gain is credited to that step's votes only.
2. **Learned α (selfishness).** Each env draws α = sigmoid(z), z ~ N(μ, σ). The policy sees α as an input,
   and the advantage mix uses that env's α. An outer learner updates μ and log σ by REINFORCE on the envs'
   final G (food), with G normalized across envs. It is never driven by the agents' own rewards.
3. **Buyers choose their suppliers.** New op `cut` (5 ops: set weight, set bias, prune, no-op, cut). A
   receiver may drop an incoming axon; that sender's slot to it stays blocked for the rest of the episode.
   Each candidate's features now include its incoming weight w_ji and the blocked flag. Aim: stop parasites
   that wire into paid neurons only to take a share of their income.

Training run: N = 512, center placement, 16 envs, fee ramp 50 → 150, 300 iterations (about 23 s per
iteration on 4 CPU threads).

### Findings

4. **Option 1 with plain gradient learning collapsed** (N = 512, 160 iterations; first version: plain
   steps, lr 0.5, 8 trials, keep-best). Of about 540 axons per env, 522 ran hidden → hidden; sensors sent
   about 10 and the motors received about 11. Learning lowered the reward-trial score (0.019 → 0.007: keep-best
   on 8 noisy trials picks noise). Once the fee arrived the network emptied (0.17 axons per agent at
   iteration 160, G ≈ 0). The cut removed the parasites (hidden → motor 9.5 → 2.2) but nothing replaced them.
5. **Why learning failed, and the fix.** Test bed: all 72 sensor → motor axons, weights ~0.05, held-out
   score on 64 trials (hand-built matched rule: 0.16).

   | learning | steps | held-out score |
   |---|---|---|
   | plain gradient, lr 0.5 (gradients are 50–5,000 through the closed loop: weights hit ±10 at once) | 20–100 | 0.02 |
   | Adam, lr 0.1, full closed-loop gradient | 30 / 100 | 0.04 / 0.09 |
   | Adam, lr 0.1, gradient cut at the body | 20 / 30 / 60 | **0.12 / 0.13 / 0.18** |

   With the fix, the learned score rises steadily with the number of random sensor → motor axons:
   0 → 0.001, 2 → 0.010, 8 → 0.022, 16 → 0.032, 32 → 0.046, 72 → 0.074. So the agents now get a
   graded signal for structure. Cost: about 51 s per iteration at N = 512 (was 22 s).

6. **Why wiring collapsed at N = 512, and the fixes** (each tested offline, then in training):

   | problem | evidence | fix |
   |---|---|---|
   | most agents' moves barely change food; the only reliable signal was the axon cost, and separate normalization of A_G and A_own blew it up to full size whatever the fee | a 10× lower fee still emptied the network | mix the advantages in food units, then normalize once (`joint_norm`); α sets the balance |
   | the body agents (25 of 512) were rarely in the PPO batch | 64 random stored agents per env | always store the body agents (`store_body`) |
   | a neuron kept its bias's share of its income, so cutting any supplier paid | motors cut sensor axons | every neuron keeps exactly 1 − market_pass (`market_fixed_keep`) |
   | the shared sensor level saturates hidden tanh neurons, so hidden paths carry no direction | across-sensor spread 0.03 vs level spread 0.53; 8 hidden relays learn to 0.026 | sensors report level − ring mean (`sensor_contrast`): relays 0.16, direct 0.35 |
   | per-weight Adam pushed every hidden bias by ~lr per step: every hidden neuron turned on and flooded the motors, so more wiring meant less food after learning | 16 random weak axons/agent: −0.032 after learning | biases are left to the agents (`learn_bias="none"`): +0.069; 16 hidden relays 0.217 > direct 0.182 |
   | rewards came from the network as wired, before learning, so a new axon looked harmful | — | reward only the learned network, at the end of the episode (`eval_every = growth_steps`) |
   | the agents' own weight/bias values (median \|w\| 0.6) made the grown recurrent net run hot (28% of hidden units saturated) | stage 1, iteration 50: 1,388 of 1,670 axons per env on sensor → motor paths, 399 hidden agents on them, food −0.004 | scale the values agents set by 0.1 (`value_scale`); lifetime learning grows what helps |

   Result (N = 512, 16 contrast sensors, σ = 0.4, α only, free connections, no cut): continuing the
   iteration-50 policy with `value_scale` 0.1, G went from about 0.01 to **0.078 at once and 0.144 by
   iteration 5**, with about 3 axons per agent, most of them on sensor → motor paths through hidden agents,
   and hidden agents earning the most market income.

   At iteration 50 of that continuation (checkpoint, 4 envs): 1,555 axons per env (3.0 per agent), 1,084 on
   sensor → motor paths (1,048 touching hidden agents), 332 hidden agents on paths, 24.5 direct sensor → motor
   axons; weights quiet (median |w| 0.07, no saturated units). Score −0.006 as wired, **0.137 after learning**.
   Ablations, each re-learned: full net 0.123; the 31 direct sensor → motor axons alone 0.039; everything
   except them 0.013. The direct axons are a backbone, and the hidden network triples the food on top of it.
7. **Learning budget, and what the hidden network does.** On a grown net, lifetime learning with 20 steps / 16
   trials scored 0.106, 40 / 16 0.255, 60 / 32 0.294; the default is now 40 / 16 (about 35 s per iteration at
   N = 512). Stage 1 continued with 40 steps for 50 iterations: G averaged 0.22–0.25 per 10 iterations (phase 1's
   best forager: 0.20); axons grew from 3.2 to 5.3 per agent.
   Final net (4 envs): 2,707 axons per env, 2,656 (98%) on sensor → motor paths, 476 of 487 hidden agents on them,
   score 0.002 as wired and 0.207 after learning. Ablations with 40 learning steps: full 0.194; the 47 direct
   sensor → motor axons alone **0.185**; everything except them 0.045. With enough learning the direct axons do
   almost all the foraging: on one smooth food patch the best controller is a direct sensor → motor map
   (tropotaxis), so the agents build a complex net that the task does not need. A food world that needs
   hidden computation (food vs a look-alike poison told apart by a second cue, several patches, moving food)
   is the next step.
8. **Food-vs-poison world (`poison=True`), first probe: not yet a test of depth.** Two odor rings (A, B, 8 sensors
   each) and a cue sensor (+1: A is food); score = food − poison. Learned (40 steps): direct wiring 0.091, 16 hidden
   relays 0.063, 32 relays 0.006. A hand-built gated circuit (hA_k = tanh(g·A_k + 3·cue − 3), the same for B with
   −cue, both to the matched motor; the stay motor offset by −w so the gated-off ring cancels) scores 0.080–0.090.
   So the direct shortcut (the cue biases the vote, e.g. stay when B is food, climb A otherwise) is as good as real
   gating here; the world needs a redesign in which the shortcut fails (cost of staying, patches close together)
   before it can reward hidden computation.
9. **Staged mechanisms** (N = 512, 16 contrast sensors, σ = 0.4, value_scale 0.1, 40 learning steps, end-only
   reward; each stage continues the previous policy for 50 iterations; averages of the last 20 iterations):

   | stage | G | found | axons per agent | cuts per env |
   |---|---|---|---|---|
   | 1: α only, free connections | 0.239 | 0.169 | 3.97 | 0 |
   | 2: + cut | 0.263 | 0.191 | 2.86 | 811 |
   | 3: + receiver prices, cap 1e-5 | 0.253 | 0.166 | 2.14 | 941 |

   Food stays about the same; each mechanism mostly thins the net. Stage 2 final net: 1,333 axons per env, 923 on
   sensor → motor paths, 318 hidden agents on them; ablations (re-learned): full 0.215, direct sensor → motor axons
   alone 0.235, everything except them 0.061. As in stage 1, the direct axons do the foraging on this task.
   Learned α stayed near 0.5 throughout (its spread grew to about 1.5): G differences between envs are too noisy
   for the outer learner to move it.
10. **No-direct anatomy (`no_direct=True`): sensors cannot reach motors, so every path runs through hidden agents.**
    Continuing the stage-1 policy with free connections and no cut (nd2, 60 iterations): G 0.02–0.08, axons
    5.3 → 3.4 per agent. Diagnosis of its net at iteration 50 (re-learned, single seed, 8 envs):

    | variant of the grown net | axons per env | learned (40 steps) | learned (80 steps) |
    |---|---|---|---|
    | as grown | 1,866 | 0.072 | 0.074 |
    | only axons on sensor → motor paths | 1,457 | 0.069 | |
    | only 2-hop relays (sensor → hidden → motor) | 57 | 0.073 | 0.184 |
    | as grown, hidden biases set to 0 | 1,867 | | 0.102 |
    | without the 48 non-sensor inputs into relays | 1,818 | | 0.090 |
    | without the 22 non-relay inputs into motors | 1,844 | | 0.097 |
    | without both (70 axons) | 1,795 | | 0.192 |
    | all candidate relay edges wired, random w 0.05 / 0.3 | 350 | 0.201 / 0.237 | |
    | a random quarter of those | 85 | 0.061 / 0.046 | |

    Two limits. (a) Too few relays: only 14 hidden agents per env take a sensor input and feed a motor (the
    candidate graph offers 50–70), and a motor hears 5 of 16 sensors on average; food tracks relay density.
    (b) Interference: about 70 axons that carry hidden activity into the relays and motors keep learning from
    working; the other ~1,700 hidden axons are harmless side branches. Per-weight Adam moves a weight whose
    gradient is pure noise by a full step, so these inputs drift instead of being turned off. A floor on the
    Adam denominator at the network RMS gradient (`learn_norm="mixed"`) helps on the grown nets (nd2 0.021 →
    0.069 on another rollout, stage-1 direct net 0.208 → 0.227) but not on random overgrown nets (4 axons per
    agent: 0.095 → 0.034; 8: 0.024 → 0.041), so it is an option, not the default. Random overgrown starts learn
    badly (0.02–0.10), from the same interference. The market pays a supplier by |input| share, not by
    usefulness, so a noisy input into a motor still earns credit: removing it is the receiver's job (cut op).
11. **No-direct runs** (each continues the stage-1 policy; free connections unless noted):

    | run | change | G (iterations) | axons per agent |
    |---|---|---|---|
    | nd2 | none | 0.02–0.08 (60) | 5.3 → 3.4 |
    | nd3 | + cut op | 0.050 → 0.007 (15), stopped | 3.4 → 1.9 |
    | nd4 | + path features (hops from a sensor / to a motor, own and candidate) | 0.01–0.04 (25), stopped | 5.4 → 3.1 |
    | nd5 | + path features, overgrown start (4 random axons per agent, w 0.05) | 0.02 → 0.005 (5), stopped | 8.1 |
    | nd6 | as nd5, + L1 shrink in learning (`learn_l1=0.5`) | mean 0.055 (15), see below | 8.1 → 6.2 |

    Offline, the L1 shrink is mixed like the RMS floor (grown nd2 net 0.014 → 0.044 at 0.2; stage-1 direct net
    0.240 → 0.250 at 0.2, 0.202 at 0.5; random 4 per agent 0.095 → 0.035; random 8 per agent 0.024 → 0.071 at
    0.5): it pays where much of the net is interference. In every run the agents prune: a random axon into a
    foraging net more often hurts than helps, so a selfish sender is right to drop it; what is missing is
    useful relays being built in their place.
12. **Every hidden hop delayed the motors by a world step (fixed: `ticks`).** With one network update per world
    step, a motor reads hidden agents from the previous step, and by then the ego-centric body has turned toward
    its last move, so a relayed command arrives rotated. Direct sensor → motor axons had no delay, which favoured
    them in every comparison above. `ticks=k` updates the network k times per world step with the sensors held,
    so paths of up to k hops act within the step. No-direct relay ceiling (all candidate relays wired, learned):
    0.324 at 1 tick, **0.414 at 2 ticks**, above the direct nets.
13. **Approach-or-avoid world (`avoid=True`): a task that needs hidden units.** One patch and a cue: +1 it is
    food (approach), −1 poison (flee); value = cue × concentration, so standing still scores 0. Turning the odor
    gradient by the cue is a product, which no sensor → motor weights can compute; tanh units gated by the cue
    can. Hand-built controllers (ring of 8 + cue): climb always −0.001; direct shortcut (climb, cue → stay) 0.199;
    gated approach/flee through 16 hidden units 0.13 at 1 tick, **0.35 at 2 ticks** (reaches the food on every
    food trial). Random overgrown wiring (4 axons per agent, N = 512), learned: full net 0.106 (1 tick) / 0.135
    (2 ticks); its 81 direct sensor → motor axons alone 0.008. Here the hidden wiring does the work.
14. **Avoid world: sensor gain matters.** With `contrast_gain=1` the ring readings are about ±0.04, too weak to
    pass through a gated unit at the weights agents set or learning reaches. Random overgrown wiring (4 per
    agent, 2 ticks), learned: contrast gain 1 → 0.088; 3 (init w 0.3) → 0.183; 10 → 0.216; 10 (init w 0.3) →
    0.243, above the best direct controller (0.199). Larger learning rates do not substitute (gain 1: lr 0.1 →
    0.088, 0.3 → 0.055, 1.0 → 0.005; noise weights drift faster).
    Training runs (17 sensors, 2 ticks, free connections, no cut, continuing the stage-1 policy):

    | run | contrast gain | G | found | axons per agent |
    |---|---|---|---|---|
    | av1 | 1 | about 0.075 (iterations 2–20) | 0.06 | 5.3 → 4.4 |
    | av2 | 10 | 0.296 at iteration 1, 0.22–0.23 through iteration 20 | 0.17–0.50 | 5.4 → 3.6 |

    av2 net at iteration 50 (re-learned, 8 envs): 1,955 axons per env (sensor → hidden 122, hidden → motor 42,
    hidden → hidden 1,692, sensor → motor 42, motor → motor 14), 399 hidden agents on sensor → motor paths. Score
    before learning 0.012, after 0.227. Ablations: full 0.253; without the direct sensor → motor axons 0.199;
    "direct only" (no axon touching a hidden agent: 55 axons) 0.228. The direct set keeps motor → motor axons, and
    motors are tanh units too, so with 2 ticks the motors compute nonlinearly among themselves: the body acts as
    a small hidden layer, and the large hidden net adds only about 0.025. The avoid world rewards nonlinearity,
    but not yet the big net.
15. **No-direct + avoid world + 2 ticks + contrast gain 10 (nd8, continuing the av2 policy): the agents grow a
    large hidden net that does all the work.** G 0.20 at iteration 1 (nd2–nd7, with one tick and gain 1, never
    passed 0.05 in no-direct); about 0.16 over iterations 26–50; axons rose from 3.8 to 4.9 per agent (no
    pruning drift). Net at iteration 50 (re-learned, 8 envs): 2,630 axons per env (hidden → hidden 2,351,
    sensor → hidden 175, hidden → motor 50, motor → hidden 39, motor → motor 15); 464 hidden agents and 2,525
    axons on sensor → motor paths; every motor reached from the sensors in 2 hops. Score before learning 0.00,
    after 0.14–0.16; with every axon touching a hidden agent removed: 0.000. Food is below av2 with direct
    axons (0.25), but here all of it comes through the grown hidden net.
    So depth failed earlier for two reasons unrelated to the agents: each hidden hop cost a world step of delay
    (`ticks`), and the sensor signal (contrast gain 1) was too weak to pass through gated hidden units.

# Phase 3: a world where bigger grown nets pay (`world="multi"`, `evo_devo_net/scale/world.py`)

Goal: a world that rewards more computation without a low ceiling, so the size of the grown net can emerge;
nothing forces its size or structure (the no-direct body plan stays). The body does not turn (`turn=False`):
sensors and moves keep fixed directions, so a command that arrives a step late is never rotated (phase 2's
`ticks` patch is not used).

World: several drifting Gaussian patches (σ 0.15, speed 0.01 per step), each with an odor feature vector
(4 channels) that mixes at the sensors; a fixed random teacher MLP of odor and a 2-bit context cue sets each
patch's worth (food or poison). Score: the value gained over standing still. Sensors: for 8 ring directions
and each channel, divisively normalized contrast; per-channel log level; cue (38 sensors).

## Findings
1. **The plain teacher was too easy.** A dense linear policy (sensors → 9 move logits) trained 1,500 Adam
   steps scored 0.43 against 0.50 for an oracle that follows the true value gradient: worth was mostly a
   linear function of the odors, so value was a weighted sum of odor channels. **Cue-odd worth**
   (`worth_odd`, flipping the cue flips every worth) still left a shortcut (linear 0.48): within a cue state
   most patches were one sign, so the cue alone chose climb vs stay. **Centring worth within each cue
   state** (about 50% food under every cue) removed it: linear 0.026.
2. **Size pays when learning is good.** Supervised imitation of the oracle's best move (of 8) from the
   sensors, then a rollout of the imitating policy:

   | hidden units | 0 | 16 | 64 | 256 | 1,024 |
   |---|---|---|---|---|---|
   | oracle-move accuracy (chance 0.125) | 0.336 | 0.347 | 0.449 | 0.479 | 0.517 |
   | rollout score (oracle about 0.5) | −0.002 | 0.002 | 0.107 | 0.159 | 0.183 |

   No plateau up to 1,024 units.
3. **The learner is the bottleneck.** The same MLPs trained by RL on the per-step food gradient (1,000
   steps, 64 trials): linear 0.026, 16 → 0.047, 64 → 0.064, 256 → 0.064, 1,024 → 0.057; 5,000 steps:
   64 → 0.103, 256 → 0.105. Far from any patch the value barely changes, so the per-step reward carries
   almost no gradient. Earlier (plain teacher), the env's lifetime learning improved steadily with the
   number of learning trials (16 → 128: 0.21 → 0.34 at 64 hidden), so signal per learning step matters.
4. **The learning budget, not the learning signal, sets the limit.** Normalizing each step's learning signal
   by the local value gradient did not help (64 hidden: 0.049 vs 0.064). The env's lifetime learning on
   random layered nets (sparse or dense first layer, with or without the hop delay, small or large initial
   weights) learned nothing in the full world even with 400 steps (−0.02 to 0.01). An easier setting that
   keeps the cue-odd structure (1 cue bit, teacher 4) is learnable and still rewards size: dense MLP, RL,
   1,000 updates: linear 0.066, 16 → 0.145, 64 → 0.185, 256 → 0.231. The same MLPs with 80 updates: 0.005
   at every size; the env's lifetime learning with 80 steps: 0.03–0.04 at every size. A fresh net per
   episode with 40–80 learning steps cannot use a bigger net in any world rich enough to reward one: that
   takes on the order of 1,000 updates.
5. **Correction: these findings measure the external learner, not the agents.** The "lifetime learning"
   (per-weight Adam through the differentiable world, added in phase 2) tunes the grown net from outside.
   That runs against the project's point: agents must do the learning themselves. Findings 3–4, and every
   phase 2 score since that learner was added (nd8 included), measure nets tuned by it, not what agents built
   and learned. In the staged runs agents also got food only at the episode's end (`--eval-every 16`).
   Persistent nets with the external learner (25 episodes × 40 steps, easier world): flat at every size with
   lr 0.1; 64 hidden reached 0.058 with lr 0.01 (stopped there). The external learner is dropped. Next
   (new branch): agents receive the reward while the net grows and acts, and adapt it themselves within a
   trajectory; candidate world: Gymnasium MuJoCo HalfCheetah, motors paid by the correlation of their
   torque with reward.

# Phase 4: HalfCheetah, agents learn online

The external learner is gone. The grown net drives a MuJoCo HalfCheetah (HalfCheetah-v5 dynamics and
reward: forward velocity - 0.1 * sum of squared torques, 1,000 control steps per episode) and agents
learn while it runs (`scale/cheetah.py`, `--world cheetah`).

* **Body.** 17 sensor agents clamped to tanh(observation / scale) (scale: 2 x its std under random
  torques), 6 motor agents whose activity is the joint torque. One network update per control step.
  Ports say what a body agent means: (part, back/front, position/velocity/torque).
* **Online.** Every `seg_steps` (20) control steps the agents act once; the body keeps running on the
  changed net. 49 growth steps + the first segment = one 1,000-step episode. Agents observe the last
  segment: its reward (G), their income, activity and correlations.
* **Rewards are flows.** G = the segment's mean reward per step minus axon costs; own_i = its market
  income in the segment minus its costs.
* **Market.** Per step, motor m gets r_mean / 6 + (u_m - mean u_m)(r - r_mean): its share of the
  reward plus the covariance of its torque with the reward. Income flows back through axons as before.
* **Lifetime.** A net lives `persist_episodes` episodes; between them only the body resets.
* Physics is cheap (about 38k control steps per second per core). One iteration (16 envs x 1 episode,
  512 agents) takes about 18 s: 9 s rollout, 8 s PPO update.

**No backprop in the hypernet.** Agents see only local information: their own activity, their candidates'
activity and correlations, and their market income. (A per-axon gradient estimate from the motors' noise,
carried back through the net one step at a time, was tried and removed: it is backprop. Following it
offline did improve the return, -231 to -123 over 20 episodes at a small step, but the agents never
learned to use it from reward.) Weight and bias edits can be increments (`--w-delta`).

**Phases 2 and 3 are invalid as evidence that agents built anything.** Three things there used backprop
through the hypernet: taylor credit (dG/dgate), the gradient features (dG/dw, dG/db, observed by the
agents, on by default) and the external lifetime learner (Adam through the world). Each hands the agents
a global learning signal the framework does not allow. They are now off by default (`grad_features=False`,
`learn_steps=0`); credit is the market. Agents see only local information plus the broadcast reward G.

# Phase 5: the game, local only

Framework: agents are neurons in a game; selfish, restrained by the game's rules to cooperate. Everything
is local except the global reward (dopamine) and MAPPO, which trains the shared policy. No backprop or
anything like it. Agents can be added (division) and removed (death). Goal: energy efficient, scalable:
per step cost O(axons).

* **Payments: local, signed, Hebbian, real time** (`scale/cheetah.py`). Dopamine d = reward - its running
  average (rate 0.1 per control step). Motor m earns d x a trace of its own noise (node perturbation; its
  input-driven activity follows the body state and confounds). Each neuron passes 80% of its income to its
  suppliers split by each axon's eligibility trace of w x_pre (its signed contribution), keeps the rest;
  payments arrive one hop per step. Memory: one trace per axon, one mean per neuron. Money is conserved.
  Pay = income x w x pre, so an axon earns by having w on the side the signal points; a selfish agent moves
  w that way, across 0 if need be.
* **Offline check of the signal** (not part of the system: every weight nudged the way its income points,
  w += lr sign(w) earn, 128 agents, 15 episodes): -262 -> about -170 (best -137); doing nothing ~ -240.
  Earlier variants failed: splitting by a Hebbian pre x post trace (the post term then appears twice and its
  sign is lost), motors paid by their torque deviation (confounded), a slow dopamine baseline (stride noise).
* **Policy halved** (trunk 128, candidate encoder 32: 91k parameters).
* **Event-driven decisions** (`--wake-bg`): an agent acts only when woken by surprise in its income, a
  change at its axons, a dopamine surprise (with probability 0.2) or chance; asleep it no-ops and the
  policy is not run for it. About 20% awake per segment; update time down about 3x.
* **Runs (512 agents, 16 envs, nets live 20 episodes, event-driven, w_delta 0.01).**
  h1 (agents see the last segment's earnings): flat at about -190; agents' weight edits follow their
  earnings at chance (50%). h2 (5x larger edits): worse (-283), still chance. h3 (agents see each synapse's
  slow earnings average): chance. Scripted check: agents that follow their earnings do earn more than
  random movers, but only about +0.00015 per step; with the G and income advantages normalized jointly,
  that is invisible next to G's noise. h4 (`--separate-norm`): agents turned selfish (pruned losing axons;
  wiring collapsed to about 3 per agent): money entered only as dopamine x noise, which averages about 0,
  so an axon was a gamble with no expected profit. h5 (+ a growth factor channel: a steady income per motor
  that flows back by |w x_pre|, like a neurotrophin supply): wiring holds (about 8 per agent); return
  -195 -> about -160 (iterations 140-280), velocity -0.10 -> about 0, then back to about -190; edits still
  follow earnings at chance. The signal is there and the incentive is there but tiny: MAPPO does not find
  it in the noise of each agent's returns.
* **Toy check of MAPPO's reach** (scratch): the same agents and policy in a game where each axon earns
  w x s + noise (s a hidden per-axon direction). Noise 0: edits align with s (+0.50) within 20 iterations.
  Noise 1 (per-step): no alignment in 200 iterations. The cheetah's per-axon earnings sit at about noise 2.
  So the selfish incentive is right, but per-agent returns are too noisy for MAPPO to pick it up.
* **Time to compete** (`--continuous`, `--upkeep`). Nets live long, continuous lives (persist-episodes
  chunks; the body restarts every 1000 control steps, the net and its payment state run on); MAPPO
  bootstraps each chunk's end with the value heads. Each motor's growth factor is a fixed budget split among
  its suppliers by |contribution| (zero-sum: one supplier's gain is another's loss). Hidden agents live on
  savings: income - costs - upkeep. Savings < 0: death (the agent's axons in and out go). Savings > div_bank:
  division into a dormant place among its near candidates (half the savings, the parent's bias, half-strength
  copies of its axons to targets the child can reach, an axon from the parent). Half the hidden places start
  dormant. Population is set by the economy: roughly growth budget / upkeep.
  First run (upkeep 1e-4): the population settled at about 37% of places with heavy turnover (about 75
  births and deaths per net per 1000 steps); wiring sparse (0.3 axons per agent); return flat.
* **PPO baseline (backprop; a yardstick only, not the system)** (`baselines/ppo_cheetah.py`, 16 envs,
  1000-step episodes, 2.4M steps). The hypernet's own network trained end to end (512 neurons, every
  candidate axon trainable, no direct sensor -> motor, one hop per control step, BPTT over 20 steps;
  about 16k weights): -200 -> +300 at 1M steps -> **+1081** at 2.4M (1.31 m/s). A 64x64 MLP: +1057 at 1M
  -> **+1377** at 2.4M. So the hypernet's architecture can run; the agents' runs sit at about -190.
* **Selection alone** (policy no-ops; scratch `sel.py`, 8 nets of 512, init 8 random axons): with savings
  from all income (upkeep 3e-5 or 1e-4) or from dopamine only, populations shrink to 6-16% of places or
  die out; deaths follow pay swings, not long-run losses; return no better than a quiet net (~-200 to -240,
  vs -340 for the untouched random net). Not a lever on its own.
* **Own plasticity** (`--plast-rate`, OP_PLAST): an agent sets eta in [-1, 1]; each segment its axons move
  w += rate x eta x g, g the axon's slow dopamine earnings (scaled per env), its bias by its own dopamine
  income. Scripted, all agents eta fixed: following *all* earnings (growth factor included) inflates
  weights (-550); dopamine-only, w += sign(w) x earnings: eta +1 about -250, eta -1 about -650 (the sign is
  right, the effect small). "div" form g = earnings / w (= dopamine x pre: node perturbation, local).
* **Noisy hidden neurons** (`hidden_noise`): every neuron adds its own noise and earns dopamine x its noise
  trace (Williams' REINFORCE for stochastic units: three-factor, local + dopamine). With eta +1, rate 0.003:
  -340 -> about -250 over 30 chunks (240k steps), slowly rising.
* **Velocity check** (the -100 returns): with motor noise 0.5 standing still costs about -100 in control,
  so return alone misleads. Scripted eta +1 (div, hidden noise 0.1-0.3, rate 0.003, 4 initial axons):
  velocity -0.11 -> about +0.05 m/s, torques larger (0.41 -> 0.50): real learning, but small; plateaus by
  ~100 chunks (8 nets, 100k steps each). Rate 0.01+: torques saturate (u -> 0.9), worse.
* **Exact REINFORCE eligibility** (diagnostic `plast_mode=elig`: per synapse, decayed post noise x pre,
  times dopamine): the same plateau (about +0.05 m/s). So the market's payment approximation is not what
  limits learning; node perturbation itself is slow here.
* **Dopamine as a prediction error** (`dop_baseline`): 46% of (r - running mean) is predictable from the
  body state before the action (gait), 33% from the motor noise (the signal). "lms": r - v.s (delta rule);
  "td": r + 0.95 V(s') - V(s), V linear in the sensors (delta rule). Part of the global signal; the net's
  weights are untouched by it. Alone, neither raised the ~+0.07 m/s plateau.
* **Wiring was the limit.** Plasticity tunes existing axons only; with 4 random axons per agent the net
  plateaus. With 16 per agent (weights 0.1), TD dopamine, eligibility 0.95: velocity -0.12 -> **+0.17 m/s**
  (return -230 -> -60) by 80 chunks (8 nets, 80k steps each), still rising.
* **Scripted rate and TD** (8 nets, eta +1, 16 axons): rate 0.006 -> **+0.33 m/s, return +32** by chunk 120
  (plateau ~0.3); TD dopamine vs running-mean: 0.20 vs 0.12 m/s at chunk 120. 1024 agents: slower (0.12 at
  chunk 228). Motor noise 0.3: no better.
* **MAPPO with agents' own plasticity**, problems found and fixed:
  - Market bug: an agent with no suppliers kept 100% of its income (else 20%), so agents cut every
    supplier (8000 cuts, wiring gone). Now every neuron passes 80% on regardless; unclaimed shares are lost.
  - Prices: the cap (1e-4 per axon) was 10x what an axon earns here, so every axon lost money. Cap 1e-5
    (with growth factor 0.1).
  - Hidden noise income (dopamine x own noise) is large and zero-mean: in an agent's reward it drowns the
    steady axon earnings; under near-random exploration prunes outpace new axons and wiring collapses
    (confirmed: without hidden noise wiring holds). `--money growth`: money (own reward) = kept growth factor;
    dopamine x noise flows only as the learning signal. Wiring then holds and grows (~15 axons).
  - Agents do not choose plasticity: eta drifts to ~0 (also when born with eta +1): one agent's plasticity
    pays the whole net, not itself.
* **Variant (needs sign-off): plasticity as a fixed local rule** (`--plast-fixed --eta-init 1`), MAPPO agents
  control structure (new axons, prunes, biases, prices). m11: return -213 -> -67 by iteration 40, velocity
  rising.
  m11 later: velocity ~0.15-0.2 m/s (sampled), no better than plasticity alone with no MAPPO (~0.28).
* `--money paid` (an agent's money = what its axons are paid: growth + dopamine shares, not its own
  dopamine x noise; ~16x less variance): wiring still collapses (0.2 axons). Dopamine-signed money is too
  noisy for MAPPO at this scale; growth-only money keeps the wiring.
* **Noise-free check**: the learned nets run worse with all noise off (-140 to -220 vs -60 to -120 noisy):
  they rely on their own noise. Returns are reported with noise on (as for PPO's sampled actions).
* **Rule tuning** (scripted, 8 nets): TD horizon 0.98 or traces 0.98 each help (~0.23-0.27 m/s at chunk 70
  vs ~0.19); weight decay 0.002 per segment hurts.
* **Long runs per net** (scripted eta +1, 2 nets each, 16 axons, rate 0.006, hidden noise 0.3; `r10`):
  TD horizon 0.99 + traces 0.98: velocity 0.40 (150k steps) -> 0.46 m/s, return up to +109 (225k);
  TD 0.98 + traces 0.98: 0.48 m/s, return +106 at 300k. For comparison PPO (backprop) on the same
  hypernet: -157 (0.03 m/s) at 320k, +300 (0.49 m/s) at 1M, +1081 at 2.4M. Still rising.
  Later: TD 0.99 holds at 0.47-0.50 m/s, return ~+110 (900k steps); TD 0.98 peaked (0.54, +151 at 450k)
  then fell to ~0.27. 1024 agents (TD 0.99): 0.31 m/s at chunk 200.
* **MAPPO + fixed plasticity with the tuned rule** (m15): worse than plasticity alone and degrading
  (-123 at it 40 -> -207 at it 90): agents' weight/bias nudges are noise against the rule.
  `--struct-only` (m16: agents only make new axons, prune, set prices; plasticity sets weights and biases,
  i.e. P2.4's "Option 1" with local plasticity in place of backprop): -180 at it 40, also behind.
* **Scale with plasticity** (scripted, TD 0.99, traces 0.98, 1 or 2 nets): 512 agents: 0.56 m/s, return
  +100 at 1.05M steps; 1024: 0.37 m/s, +41 at 280k; **2048 (1 net): 0.49 m/s, return +115 at 120k** --
  bigger learns faster so far. m16 (MAPPO, struct-only) at it 75: -154 (agents now no-op 95%).
  2048 dip at chunk 180 was transient: +156 / +170 (0.52-0.56 m/s) at chunks 210-240. **4096 (1 net):
  +109 at chunk 60, +171 at 80, ~0.56 m/s** (~9 s per 1000 control steps on one core). Slow-normalized
  steps (2048): +152 at chunk 80; rate 0.003: slower (~0.3 m/s). Bigger nets learn faster.
* **Container restart cut these runs short.** 4096 (1 net): **+204, 0.61 m/s at chunk 160** (best so far).
  2048 slow-norm: +155 at 180, then ~0 (torques up to 0.9). 8192: unstable early (-766 at chunk 15, -247 at 45).
* **Plasticity + life** (1024 agents, money = growth only, upkeep 3e-4, savings 0.3 at birth, divide at
  0.6, half the places alive at start): heavy turnover (~30 births/deaths per net per 1000 steps), about half
  the places alive; return +117, 0.58 m/s at chunk 195 vs 0.37 m/s for 1024 without life at chunk 280.
* **Life vs no life, relaunched** (`r11`): 4096 places with life (21% alive, ~1300 births and deaths per
  1000 steps): **+237, 0.63 m/s at chunk 80** vs +171 / 0.57 without life. 1024 with life: +104 / 0.51
  at chunk 160 vs -127 / 0.18 without at 120. Single nets, noisy.
  Later: 4096 with life **+260, 0.74 m/s at chunk 160** (no life: +147 / 0.56 at 120); 1024 with life
  ~0.45-0.52 m/s at chunks 280-400 (no life: 0.31 at 200). Life helps at both sizes.
* **Best so far: 4096 places with life, +312, 0.76 m/s at chunk 400** (400k steps, one net; alive ~23%).
  4096 without life: +299 at 180 then +114 at 200 (noisier). 8192 with life (rate 0.006): fails (-290 at
  chunk 90); suspected cause: steps are normalized by the net-wide signal size, and in big nets most axons
  earn ~0, so active axons take oversized steps. Testing rates 0.003 / 0.0015 at 8192.
  8192 with life at chunk 45: rate 0.003 ~0.15-0.18 m/s (best of the three); 0.0015 ~0; axon-only step
  normalization (rate 0.006) ~0. 4096 without life slides later (+300 -> ~+30 by chunk 260, torques to
  0.96); with life it stayed stable (u ~0.85).
* 4096 without life, chunk 300: **+502, 1.06 m/s** (one body episode; torques ~0.98). 8192 with life at
  chunk 90: rates 0.006 / 0.003 / axon-norm all ~0 or negative; 0.0015: ~0.13 m/s, slowly rising.

4096 without life peaked at +584 (1.12 m/s) at chunk 320, then swung back to +110..+170 (u ~0.9). The life result did not reproduce: seed 1 (alive_frac 0.25) stayed near 0 m/s through chunk 220 (seed 0: +200 at the same point). 8192 with life at rate 0.0015: ~0.2 m/s at chunk 195. Next: a seed-1 check of the no-life 4096 run, and 8192 with the body at the centre (placement=center; short paths whatever N).
Seed check (4096, no life): seed 1 -178 at chunk 120 vs seed 0 +147; weight decay 0.003/segment (seed 0) -213 at 120: decay hurts. Results are strongly seed-dependent. 8192 + life: rate 0.0015 strips reached 0.22 m/s at chunk 299; centre body at rate 0.003 0.15-0.18 m/s by chunk 90-120 (strips at 0.003: ~0).

**Correction.** Every sel.py result above (the scripted runs, including +584 at 4096 and the 8192 runs) used a hard-coded weight rule applied to all axons, with no agent decisions. It is not the system and does not count. From here on only MAPPO agents change weights and structure: no plast_rate, no eta, no fixed rule. Runs m17/m18: 512 agents, money=all, w_delta 0.01/0.03.

## Phase 6: MAPPO only (agent system)
- a1/a2 (audited PASS; MAPPO only, cuts allowed, w_delta 0.01/0.03): collapsed by mass cutting. Axons per agent went 16 -> 0.12 (a1, it 55) and 1.0 (a2, it 50); ret -223 / -305. Stopped.
- Researcher's diagnosis: one 0.01 nudge on 1 of 32 axons per decision is ~32x too little edit throughput, and total money is too noisy a reward. New action OP_EDIT (--edit-all, audited PASS): one decision samples a value for every own axon from the shared per-axon head. Runs e1 (no cut), e2 (cuts), e3 (no cut, w_delta 0.03).
- e1-e3 (edit-all): collapsed again, now by PRUNE (no cuts needed): axons 13 -> 0.2 by it 25, then ~90% NOOP. Cause: a silent net beats a random one on the global reward (no backwards running, no control cost), and alpha ~0.5 makes that half of every agent's reward.
- e4 (alpha fixed 0: own money only) and e6 (alpha 0 + init_w 0.02): no collapse, axons ~15, but ret flat ~-220 at it 75; EDIT chosen ~2%. e5 (init_w 0.02, learned alpha): collapsed. So the global term drives the collapse.
- e7: alpha 0, money=paid (own reward = what its axons are paid downstream, without the zero-mean own-noise income).
- e4 (alpha 0, money=all) degraded to -323 by it 285. e6 -650. e7 (money=paid): weights inflate for the unsigned growth share, u 0.99, ret -590.
- e8 (alpha 0, money=dop: only signed dopamine shares paid downstream): best so far, -112..-125 at it 45-75, but axons drain (4 -> 1.4) by PRUNE: pruning is a free exit from negative pay. e9 (same, w_delta 0.03): -137 at it 105.
- e10/e11: money=dop, alpha 0, no PRUNE action (w_delta 0.01/0.03).
- **e10 (MAPPO only; auditor CONFIRMED):** money=dop, alpha 0, edit-all, no prune, no cut, w_delta 0.01. ret -439 (it 175) -> +571 (it 235), first climb with agents deciding everything. Caveats (auditor): training return with exploration noise on, no noise-free eval; peak, then +493 at it 250; 0.88 m/s is the last segment's velocity (0.69 at it 240). e11 (w_delta 0.03): +274 at it 240. e8/e9 (prune allowed) drained their axons and failed. Seeds 1/2 (e12/e13) running.
- 600 iterations: e10 ends +230..+344 (peak +571 at it 235), e11 ~+320, seed 2 (e13) +285..+333 at it 335, seed 1 (e12) -426 at it 335. 2/3 seeds learn. All learners saturate torques (u ~1.0, ctrl cost ~-600/episode), which caps the return. Next: f1 value_scale 0.3 (weights capped at 3), f2 motor_noise 0.25, f3 seed 3.
- Seed 1 (e12) learned late: -128 (it 520) -> +355 (it 595). 3/4 seeds learn; seed 3 (f3) stuck saturated at -597 (u 0.98, velocity 0). f1 (weights capped at 3): ~+350, no change. f2 (motor noise 0.25): peak +650 at it 195, then ~+300. All learners plateau ~+300..+370 with saturated torques.
- g1/g2: wire_cost 1e-4 / 1e-3 (owner pays |w| x length: a fixed local energy cost, enters the agent's own reward). g3: wire_cost 1e-4 on the stuck seed 3.
- wire_cost 1e-4 (g1): +515..+567 at it 295-345 with torques coming off saturation (u 0.97 -> 0.87), then +107 at it 370 (volatile). 1e-3 (g2): too strong, ~-250, stopped. Seed 3 + 1e-4 (g3): ~-300 at it 370. f2 ended ~+330. Next: g4 wire_cost 3e-4.
- g1 (wire 1e-4) crashed from +567 (it 320) to -600 by it 595: every motor pinned at +-1, velocity 0. g5 (wire 1e-4, policy lr 3e-4) and g3 (seed 3) sit in the same -600 trap; g4 (wire 3e-4) ~+300, saturated. Saturation absorbs: a pinned motor's noise moves nothing, so dopamine pay carries no signal and nothing pushes weights back.
- New game cost act_cost: each non-sensor neuron pays act_cost x its mean squared activity (energy; local; fixed). h1/h2: wire 1e-4 + act 1e-4 / 3e-4; h3: act 3e-4 on seed 3.
- act_cost did not stop the trap: h2 (3e-4) fell to -593, h3 (seed 3) stuck at -582; h1 (1e-4) ~+330 saturated. g4 crashed to -471 at it 595.
- Suspect: edit-all sums the entropy bonus over ~15 axons, so edit noise is pushed up ~15x harder; e10's entropy rose over training (-0.15 -> +0.26). Noisy edits make |w| random-walk into saturation, which absorbs. i1/i2: entropy_coef 0.001 / 0 (wire 1e-4); i3: 0.001 on seed 3.
- Entropy: lower bonus stops saturation (u 0.4-0.7) but slows learning. At it 345: i2 (0) ~0 (-20..+49), i1 (0.001) -143, i3 (0.001, seed 3) -219. h1 (0.01) decayed to +158 at it 595. i4: entropy 0.003.
- At it 595: i1 (entropy 0.001) learned late, +404 at it 545, +273 at 595, saturating again (u 0.98); i2 (0) +56; i3 (seed 3) -204. i4 (0.003): +207..+277 at it 270-345, u 0.85.
- Summary of 512-agent MAPPO-only: learners plateau around +300..+400 (peak +650), seed 3 never learns, saturation keeps returning. PPO-with-backprop CONTROL: +1081.
- Scale (priority): j1/j2 = 2048 agents, entropy 0.003 / 0.01, wire 1e-4.
- Entropy 0.003 is the best setting so far: i4 (seed 0) stable +290..+350 to it 595 (u 0.92); i6 (seed 3, never learned before) +406 at it 395; i5 (seed 1) -358 at it 395 (seed 1 learned late before too).
- 2048 agents: j1 (entropy 0.003) +337 at it 175, earlier than any 512 run; j2 (0.01) -341 at it 175.
- j1 (2048, entropy 0.003) holds ~+330 at it 275: same plateau as 512. j2 (2048, 0.01) and i5 (512 seed 1, 0.003) fell into the -600 pinned trap; i6 (seed 3) ended +331.
- Root cause guess: a neuron is paid dopamine x its injected noise even when saturated, where that noise changes nothing; its pay (and what it passes to suppliers) becomes pure noise, so suppliers' weights drift. eff_noise: pay on the actual output wobble tanh(drive+noise) - tanh(drive), which is 0 when pinned, so the wire cost can shrink the weights back. k1/k2/k3: eff_noise, seeds 1/0/2 (512, entropy 0.003, wire 1e-4).
- eff_noise: worse. k1 (seed 1) -456, k2 (seed 0) fell into the trap (-595), k3 (seed 2) ~-130, all at it ~400. Hypothesis rejected; off by default. j1 (2048) holds ~+330 at it 375.
- Success-rate check of the best setting (entropy 0.003, wire 1e-4): seeds 2, 4, 5 (s2/s4/s5).
- j1 (2048) stopped at it ~380, ~+330 plateau.
- Researcher: likely trap cause: under money=dop motors earn ~nothing (no downstream), so their free bias edits get no signal; only the entropy bonus moves them, biases random-walk into saturation, which absorbs. Fits "more entropy -> more traps". Fix: motor_own_dop (motors keep their share of their own dopamine x noise, the node-perturbation signal for their bias). m1: seed 1 (trapped as i5) with it.
- motor_own_dop did not stop the trap (m1, seed 1: -596 at it 395). Best setting over seeds (entropy 0.003, wire 1e-4): seeds 0, 2, 3, 5 learn (+280..+350); seeds 1, 4 trap. s2 dipped to +165 at it 415.
- Added diagnostics to the log (bm/bh: mean |bias| motor/hidden; wm: summed |w| into each motor; w: mean |w|). d4 (trap seed) and d0 (learner) rerun with them to see what diverges.
- **Trap diagnosed** (d4 trap seed vs d0 learner): in the trap, biases blow up (motor |b| 0.04 -> 1.22, hidden 0.04 -> 0.95 by it 200) while weights look alike (w 0.25 vs 0.15, |w| into motors 2.5 vs 2.3). In the learner biases stay ~0.09. Bias edits were free. s2/s5 (learners) ended at +399/+385 (it 600).
- Fix: bias_cost (each neuron pays bias_cost x |bias|; fixed, local energy). b4a/b4b: seed 4 with 1e-4 / 1e-3; b1b: seed 1 with 1e-3.
- bias_cost: 1e-4 rescued seed 4 (b4a: +280..+380 at it 265-385, though |w| into motors grew to 8.7); 1e-3 held biases (0.27) but seed 4 still drifted to -542 (b4b) and seed 1 trapped (b1b, -598, |b| 0.45, |w| into motors 3.5). The trap is saturation in general (biases or weights). d0 (learner, no bias cost) +334 at it 595.
- motor_noise_out (auditor PASS): motor noise is added to the torque, clipped to +-1, so a pinned motor's noise still moves it inward and its dopamine x noise pay carries a signed restoring signal. n1/n4/n0: seeds 1, 4, 0.
- motor_noise_out: worse, rejected. At it 415: n1 (seed 1) -173, n4 (seed 4) -317 with hidden |b| -> 1.65, n0 (seed 0, a learner before) -442 with |w| into motors exploding to 19.7.
- b4a (seed 4, bias_cost 1e-4) held +285..+340 to it 595 (weights into motors kept growing to 12.6). Seed sweep with bias_cost 1e-4: c1/c0/c2/c3.
- bias_cost 1e-4 sweep at it 445: c0 +332, c2 +201, c3 +392 (but |w| into motors 34, u 1.00), c1 (seed 1, always trapped before) -6 and rising. With seed 4 (b4a), no seed trapped so far.
- bias_cost 1e-4, it 595: seed 0 +321, seed 2 +386, seed 3 +350 (|w| into motors 46, u 1.00), seed 4 +285 (b4a); seed 1 reached +74 at it 535 then fell to -431 as motor |b| rose to 2.09. 4/5 learn. Next: seed 1 with bias 1e-4 + motor_own_dop (c1m) and bias 3e-4 (c1b); seeds 5, 6 with bias 1e-4.
- it 445: c6 (seed 6, bias 1e-4) +508; c5 (seed 5) trapped -596; c1b (seed 1, bias 3e-4) sliding (-135); c1m (seed 1, bias 1e-4 + motor_own_dop) learned, +324 (|w| into motors 32). Bias 1e-4 alone: 5/7 seeds learn. Next: bias 1e-4 + motor_own_dop on seed 5 (c5m) and seed 0 (c0m).
- it 595: c6 (seed 6, bias 1e-4) +537 (best stable plateau); c1m (seed 1, bias + motor_own_dop) +264..+355 (|w| into motors 37).
- bias 1e-4 + motor_own_dop is not a clean win: seed 0 (c0m, a learner otherwise) trapped (-596, |b| ~0.9); seed 5 (c5m) was trapped (-532 at it 385) but escaped (u 0.90 -> 0.43, weights into motors shrinking 2.35 -> 1.61; -229 at it 445). Trap outcome looks largely stochastic per run; ~1/4-1/3 of runs trap with any setting tried.

**Correction (cost).** The Hebbian pass-on market (every neuron passes hebb_pass of its income to its suppliers, per axon, every step) moves credit backward hop by hop and costs O(axons) per step, the same order as backprop. It breaks the framework. Every phase-6 result (e10 onward, money=dop) relies on it and DOES NOT COUNT as a result of the system. What carries over: free biases drive the pinned-torque trap (bias cost helps); alpha 0 stops collapse by pruning; OP_EDIT's summed entropy needs a smaller coefficient. CLAUDE.md and the auditor now FAIL backward credit flow and backprop-order learning cost.

## Phase 7: strictly local game (money=local), 2026-12-17
No pass-on. Per-neuron traces O(N)/step; synapse stat dop x pre x post sampled every 25 steps; corr from 4 sampled steps.
Audited cost about 16% of forward pass. All runs 512 agents, edit-all, no-cut, no-prune.
- L1 (alpha 0, wire/bias cost 1e-4, stride 25), seeds 0/1/4: FAILED. NOOP 0.95-1.00, ret -187..-214 at it 65.
- L2 (alpha 0, local-trace-decay 0.96, no costs): FAILED, ret -239.5 at it 95. zc (z consistency) noise, -0.14..+0.25.
- L2ref (same, default decay): FAILED, ret -248.0 at it 95.
- G1 (alpha 1, global reward only): FAILED at 100 it, ret -205.6. G05 (alpha 0.5): FAILED, ret -227.0.
Diagnosis (researcher): pre x post x dop without variability measures body-state/reward correlation,
not the effect of a weight change; per-segment signal is noise, so selfish agents pick NOOP.
Noise-based node perturbation was proposed but not used (user rejected injected noise).
- G1long (alpha 1, 600 it planned): FAILED, flat ret -175..-213 at it 120-190; stopped at it 190.
- CORRECTION: --fixed-alpha was parsed but never applied (fixed in a282d00). In L1/L2/L2ref/G1/G05/G1long
  alpha was learned per env (log shows alpha mean ±~1.0), not fixed at the stated value. Those runs test
  the local game with a learned, random alpha, not alpha 0/0.5/1.

## Phase 8: 4096 HNs, 160 axons, noise post-signal, linear edit head (audited PASS at 6240846)
Cost/fwd (ops): hebb 0.25, policy 0.45, ppo 0.29 (wall ppo 0.02). Backprop ~2x.
- N4k s0/1/4 (w-delta 0.01, init-w 0.1, no costs): FAILED, pinned torque, ret -600 by it 30.
- T1 (w-delta 0.003, init-w 0.03): s0 ret +200..+404 from it 50 (u 0.98, w ~0.26); s1/s4 flat to it 25 (stopped early).
- T2 (as N4k + wire/bias cost 1e-4): s4 +352 at it 20 (upright, vx +0.97, bang-bang); s1 +244..+425 to it 75 (w grows to 7); s0 pinned -600.
- CONTROL lr 0 (T2 s1, policy frozen): w stays 0.08, ret -135..-297 to it 35. Gait needs MAPPO learning.
- Researcher: saturated motors make the noise signal meaningless; traces carried across segments made "fresh" evidence overlap z_obs.
- Fix tests, seed 1, 150 it (audited PASS at 3095fa9): A --local-trace-reset: +438 at it 25, +398 at it 120 (w 0.14).
  B --edit-cost 0.01: flat -130..-234. C both: flat -165..-266. Edit cost blocks learning.
- A config 600 it: s4 +408 at it 60; s0 pinned -595 (stopped at it 60); s2 launched.
- T1 s0 (no reset) still +234..+418 at it 365.

## Phase 9: researcher-designed policy and games (branch restarted from main 008f1ec)
- Policy design A, --edit-head latent (5-dim z per decision, dW_k = w_delta*w_max*clip(f_k.z)); audited PASS 0a6a32c.
  Cost/fwd at N=4096 (ops): hebb 0.25, policy 0.12, ppo 0.10, total ~0.47 (backprop ~2x). Pass-on market code deleted.
- LAT (4096 HNs, 160 axons, trace reset, alpha 0), 600 it, final / best:
  s0 -585.5 / +412.8 (gait lost, pinned); s1 -599.9 / +540.4 (gait lost, pinned); s2 -145.3 / -94.8 (never learned);
  s4 +292.1 / +481.2 (gait held, wm grows to 81). 1/4 holds a gait at the end. FAILED as a reliable learner.
- Researcher: unbiased random edits diffuse weights (wm grows in every seed); shared-policy updates move all HNs at once.
- Built and audited (PASS): --game twins (81a6cf7), --consolidate T and --policy-anchor/--target-kl (c3e1101).
- Built (not yet audited): --game castes (op SET_ROLE: value > 0 explorer, amplitude a = caste_a_max*v/w_max, noise on its
  output; every non-sensor's post = explorer-driven input w*xi (+ motors' own noise); explorer pay a^2 (e^2 - own running
  var of e)/seg, e = sum dop x own eps trace; --explorer-cost x a^2; explorers: no EDIT/SET_B, SET_W new axons only) and
  --game colonies (colony ids, op DIVIDE keeps the id, own credit pooled over same-colony axon neighbours one hop, op POLICE
  cuts a foreign incoming axon at --police-cost; no queen sign vector). Old configs bit-identical (checked).
- Built (not yet audited), all flags default off, old configs bit-identical (5 seeded smokes, every non-timing log column):
  --game junctions (op JUNCTION toggles the agent's own channel to one near hidden candidate that lists it too; ONE-SIDED:
  i-j coupled if either holds a channel, holder pays --junction-cost per step, cap --junction-max partners; scores
  [f_k, 1, open_k].q_j(h); coupled HNs mix x += g (mean partner x - x) one hop per step, noise = mean of own and direct
  partners' raw eps, credit pooled once per segment over direct partners; POLICE closes and blocks a neighbour's channel to me).
  --neuron osc --osc-frac f (phase/amplitude oscillators, op TUNE: 3 Gaussian steps, pay = steps x own normalized evidence
  z_nu, z_R, z_kappa; post for axon credit eps (-kappa sin th), --osc-raw-trace: eps); --osc-frozen is a CONTROL.
  --slow-obs (own output - EMA, tonic dopamine slow G - decayed max). --consolidate-choose (tag length {2,8,32}, categorical
  in the edit decision, logp included).
- Cost fixes: castes explorer noise sample-and-hold (local_stride steps; input scatter only on sample/weight change; cached
  explorer axons with incremental role updates; exact closed-form held trace). Games ops/fwd at ~140 axons/HN, explorer
  frac 0.48: 0.501 -> 0.032 (0.040 with a role change every segment). Junctions: masks for deciders only, sparse channel
  list, activity mixing counted as forward: ext ops/fwd 0.122 -> 0.030 (0.045 with 2.5% deciders per segment).
- CON (--consolidate 2, on LAT), 600 it, final / best: s0 -223.7/-119.3; s1 -215.8/+119.6; s2 -194.4 (it 565)/-82.3;
  s4 -480.6/-73.7. FAILED: weights bounded but no learning; reverts ~8x captures; policy collapses to NOOP.
- Screening protocol and design queue: docs/game_queue.md.
