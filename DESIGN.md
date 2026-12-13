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

**Tasks** are Boolean functions of the 3 input bits, all balanced: `copy` (bit 0), `xor` (bits 0, 1),
`majority3` and `parity3`. Training starts with the easy ones.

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
  the target pattern. A **GRU (512)** is planned on top of it (`use_gru`, a later milestone).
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
- **Device:** CUDA when available, otherwise CPU (`get_device`). `force_cpu` keeps it on CPU.

## 7. Files

```
evo_devo_net/config.py   dataclass configs + device selection
evo_devo_net/env.py      batched growth environment, network evaluation, G and D_i
evo_devo_net/model.py    shared actor-critic
evo_devo_net/mappo.py    rollouts, GAE, PPO update, training loop
evo_devo_net/viz.py      training curves, network drawing, truth table
train.py                 command-line training (writes runs/<name>/{config.json,log.csv,model.pt})
notebooks/colab_demo.ipynb   run everything in Colab
tests/test_env.py        environment and model checks
```

## 8. Milestones

1. ✅ Environment, tests, MAPPO with a feedforward trunk.
2. ⏳ Solve the easy tasks (copy, xor), then parity3.
3. Experiments sweeping α (1, 0.5, 0): compare final G and network structure.
4. GRU trunk.
5. Option 2: the agent *is* the neuron's transfer function at run time.
6. Agents that change during the run: die, divide, specialize.
7. **Sequential task, a foraging "animal".** The grown network controls an animal in a 2D world
   with food spread as a Gaussian concentration field. A small patch of input agents senses the
   local food concentration. The outputs are 8 movement directions plus "stay". The task reward
   is food eaten over an episode. This replaces fixed Boolean functions with a closed loop,
   which makes the recurrent (cyclic) structure useful.
