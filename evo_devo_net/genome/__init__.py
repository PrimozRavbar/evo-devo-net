"""Genome game: a shared policy (trained by ES on the global score) run locally by every HN grows
the net from a fixed seed each episode; the grown net drives a MuJoCo HalfCheetah."""
from .episode import GameConfig, run_episode
from .es import Adam, centred_ranks, es_grad
from .net import Net, OP_NAMES
from .policy import PolicySpec
