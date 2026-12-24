"""Task harnesses for the dynamics-task search (2026-12-24): NARMA-10, memory capacity, bandits.

No torch, numpy only. Any net plugs in through states_fn(u) -> X (T x N) (reservoir tasks)
or an agent with reset(n)/act()/update() (bandit).
"""
