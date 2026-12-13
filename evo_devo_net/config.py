"""Configuration for the hyper-neuron MAPPO system."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import torch


@dataclass
class EnvConfig:
    n_agents: int = 32
    n_inputs: int = 3            # input agents (one per input bit)
    n_outputs: int = 1           # output agents (v1 supports 1)
    task: str = "parity3"        # copy | xor | majority3 | parity3 | forage
    # forage (n_inputs=5 sensors and n_outputs=9 moves are set automatically)
    forage_trials: int = 8       # trials (animal start, food position) per environment
    forage_steps: int = 30       # world steps per trial
    forage_net_steps: int = 1    # network propagation steps per world step (1: hidden agents hold
                                 # the previous step's signals, so the net can compare over time)
    food_sigma: float = 0.25     # width of the Gaussian food field
    sensor_offset: float = 0.08  # distance of the 4 compass sensors from the animal
    forage_step_size: float = 0.05
    forage_beta: float = 5.0     # softness of the move choice
    forage_drive: float = 0.0    # innate forward drive: logit bonus for 'forward' (ego frame), like a CPG
    found_radius: float = 0.1
    sensor_mode: str = "local"   # local: 5 sensors in a tiny patch (local_patch) at the body, each
                                 # tanh(1 + log c / 3); direction must be inferred from movement.
                                 # weber: compass sensors at sensor_offset report log-concentration
                                 # differences to the centre; absolute: 2c - 1 at sensor_offset
    local_patch: float = 0.003   # local: spacing of the sensor patch
    local_phasic: int = 0        # local: how many of the 5 patch sensors adapt (report the change in
                                 # log c since the last step, tanh(sensor_gain * d log c)); 0 = all tonic
    motor_frame: str = "ego"     # ego: the 8 directions are relative to the animal's heading
                                 # (forward, forward-left, left, ..., back, ...); world: compass
    sensor_gain: float = 2.0     # weber: compass input = tanh(gain * (log c_k - log c_centre))
    role_placement: str = "strips"  # strips | random
    strip_width: float = 0.15
    grad_features: bool = True   # agents sense dScore/dw for their potential axons and dScore/db (error signal)
    grad_scale: float = 5.0      # feature = tanh(grad_scale * gradient)
    n_markers: int = 4           # random identity features per agent, re-drawn each episode (symmetry breaking)

    growth_steps: int = 16       # T: growth steps per episode
    prop_steps: int = 10         # S: propagation steps when evaluating the network
    max_out: int = 4             # outgoing connection budget per agent
    max_in: int = 4              # incoming connection capacity per agent
    w_max: float = 3.0           # |weight| and |bias| bound (tanh squashed)
    wire_cost: float = 0.001     # c in  G = task_score - c * sum |w| * dist

    learn_steps: int = 0         # >0: lifetime learning. The grown network's existing weights and biases
                                 # get this many gradient steps before G is measured (Baldwin effect)
    learn_lr: float = 0.5
    allow_move: bool = False     # hidden agents may migrate (op "move": a small 2D step)
    move_step: float = 0.05      # largest step per growth step (unit square)
    dense_D: bool = True         # False (with learn_steps>0): exact learned D_i only at the episode end
                                 # (paid as a final reward); during growth agents see a cheap estimate
                                 # without learning. About N times less learning per episode.
    alpha: float = 0.5           # r_i = alpha*G + (1-alpha)*D_i
    dense_reward: bool = True    # potential-based: reward = change of G / D_i per step


@dataclass
class ModelConfig:
    enc_hidden: int = 256        # 2-layer MLP encoder width
    cand_hidden: int = 64        # per-candidate scorer width
    global_hidden: int = 128     # critic's global-state encoder width
    use_gru: bool = False        # recurrent trunk (planned, not in v1)
    gru_hidden: int = 512
    init_log_std: float = -0.5
    signal_dim: int = 0          # >0: agents emit learned signals (differentiable, along axons + broadcast)
    signal_rounds: int = 1       # rounds of signalling before acting
    mean_bound: float = 2.5      # |pre-tanh mean| bound, keeps both weight signs reachable
    log_std_range: tuple = (-1.5, 0.5)


@dataclass
class PPOConfig:
    n_envs: int = 64             # parallel environments
    iterations: int = 300
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    agent_subsample: int = 0     # >0: agents per env used in each minibatch update (0 = all)


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    seed: int = 0
    use_cuda: bool = False       # CPU by default; CUDA only when asked for (and available)
    log_every: int = 10
    out_dir: str = "runs/default"
    init_from: str | None = None  # checkpoint to start from

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Inverse of to_dict (e.g. a checkpoint's "config"); unknown keys are ignored."""
        cfg = cls()
        for k, v in d.items():
            sub = getattr(cfg, k, None)
            if isinstance(v, dict) and sub is not None:
                for kk, vv in v.items():
                    if hasattr(sub, kk):
                        setattr(sub, kk, tuple(vv) if isinstance(vv, list) else vv)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def get_device(use_cuda: bool = False) -> torch.device:
    """Always CPU unless use_cuda=True is asked for explicitly (and CUDA is available)."""
    if use_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
