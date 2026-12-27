"""CONTROL gap check: MinAtar (breakout, freeway; sticky 0.1). PPO, fixed wall budget (--minutes), 1 thread.
Arms:
  cnn  : backprop. MinAtar-paper net (Conv3x3x16, ReLU, FC128, ReLU) shared trunk, pi + v heads, all trained.
  rand : UNTRAINED random leaky tanh recurrent net N (frozen; spectral radius rho, input N(0,1)*in, leak),
         state reset at episode end; PPO trains ONLY a linear pi head + linear v head on the state.
  noop : uniform random actions (floor).
Score = mean return of the last 100 finished training episodes (stochastic policy) at the end of budget.
CONTROL only, not a framework result.
"""
import argparse, time
from collections import deque
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
p = argparse.ArgumentParser()
p.add_argument("--game", required=True)
p.add_argument("--arm", choices=["cnn", "rand", "noop"], required=True)
p.add_argument("--N", type=int, default=256)
p.add_argument("--rho", type=float, default=0.9)
p.add_argument("--inw", type=float, default=0.5)
p.add_argument("--leak", type=float, default=0.5)
p.add_argument("--minutes", type=float, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--envs", type=int, default=8)
p.add_argument("--rollout", type=int, default=128)
p.add_argument("--lr", type=float, default=0.0, help="0: 3e-4 cnn, 1e-3 rand heads")
p.add_argument("--ent", type=float, default=0.01)
a = p.parse_args()
from minatar import Environment
t0 = time.time()
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
envs = [Environment(a.game, sticky_action_prob=0.1) for i in range(a.envs)]
for i, e in enumerate(envs):
    e.seed(a.seed * 100 + i)
    e.reset()
C = envs[0].state_shape()[2]
nact = envs[0].num_actions()
obs = lambda: np.stack([np.transpose(e.state(), (2, 0, 1)) for e in envs]).astype(np.float32)
rets, ep_r, steps = deque(maxlen=100), np.zeros(a.envs), 0
if a.arm == "noop":
    while time.time() - t0 < a.minutes * 60 and steps < 300000:
        for i, e in enumerate(envs):
            r, d = e.act(int(rng.integers(nact))); ep_r[i] += r
            if d:
                rets.append(ep_r[i]); ep_r[i] = 0; e.reset()
        steps += a.envs
    print(f"RESULT CONTROL minatar {a.game} noop steps {steps} ret100 {np.mean(rets):.2f} episodes {len(rets)}", flush=True)
    raise SystemExit


class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.t = nn.Sequential(nn.Conv2d(C, 16, 3), nn.ReLU(), nn.Flatten(), nn.Linear(16 * 64, 128), nn.ReLU())
        s.pi, s.v = nn.Linear(128, nact), nn.Linear(128, 1)
        nn.init.orthogonal_(s.pi.weight, 0.01); nn.init.zeros_(s.pi.bias)

    def forward(s, x):
        z = s.t(x); return s.pi(z), s.v(z)[:, 0]


class Head(nn.Module):
    def __init__(s, N):
        super().__init__()
        s.pi, s.v = nn.Linear(N, nact), nn.Linear(N, 1)
        nn.init.zeros_(s.pi.weight); nn.init.zeros_(s.pi.bias)

    def forward(s, x):
        return s.pi(x), s.v(x)[:, 0]


if a.arm == "cnn":
    model = CNN(); lr = a.lr or 3e-4
    pre = lambda o, h: (torch.tensor(o), h)
    fwd = 2 * (C * 16 * 9 * 64 + 1024 * 128 + 128 * (nact + 1))
else:
    N = a.N
    g = torch.Generator().manual_seed(1000 + a.seed)
    W = torch.randn(N, N, generator=g); W *= a.rho / torch.linalg.eigvals(W).abs().max()
    W = W.T.contiguous()
    Win = torch.randn(C * 100, N, generator=g) * a.inw
    b = (torch.rand(N, generator=g) - 0.5) * 0.4

    def pre(o, h):
        h = (1 - a.leak) * h + a.leak * torch.tanh(h @ W + torch.tensor(o).reshape(len(o), -1) @ Win + b)
        return h, h
    model = Head(N); lr = a.lr or 1e-3
    fwd = 2 * (N * N + C * 100 * N) + 2 * N * (nact + 1)
npar = sum(p_.numel() for p_ in model.parameters())
opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
h = torch.zeros(a.envs, a.N)
it, gamma, lam = 0, 0.99, 0.95
while time.time() - t0 < a.minutes * 60:
    S, A, LP, R, D, V = [], [], [], [], [], []
    with torch.no_grad():
        for t in range(a.rollout):
            x, h = pre(obs(), h)
            lg, v = model(x)
            dist = torch.distributions.Categorical(logits=lg)
            act = dist.sample()
            rr, dd = np.zeros(a.envs, np.float32), np.zeros(a.envs, np.float32)
            for i, e in enumerate(envs):
                r, d = e.act(int(act[i])); ep_r[i] += r; rr[i] = r
                if d:
                    rets.append(ep_r[i]); ep_r[i] = 0; e.reset(); dd[i] = 1
                    if a.arm == "rand":
                        h[i] = 0
            S.append(x); A.append(act); LP.append(dist.log_prob(act)); R.append(rr); D.append(dd); V.append(v)
        steps += a.envs * a.rollout
        xl, _ = pre(obs(), h.clone()) if a.arm == "rand" else pre(obs(), h)
        nv = model(xl)[1]
    adv = torch.zeros(a.rollout, a.envs); last = torch.zeros(a.envs)
    for t in reversed(range(a.rollout)):
        nxt = nv if t == a.rollout - 1 else V[t + 1]
        nd = 1 - torch.tensor(D[t])
        delta = torch.tensor(R[t]) + gamma * nxt * nd - V[t]
        last = delta + gamma * lam * nd * last; adv[t] = last
    Vt = torch.stack(V); ret = (adv + Vt).reshape(-1)
    S, A, LP, adv = torch.cat(S), torch.cat(A), torch.cat(LP), adv.reshape(-1)
    B = len(A)
    for ep in range(4):
        perm = torch.randperm(B)
        for mb in perm.chunk(4):
            lg, v = model(S[mb])
            dist = torch.distributions.Categorical(logits=lg)
            ratio = (dist.log_prob(A[mb]) - LP[mb]).exp()
            ad = adv[mb]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            pl = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
            loss = pl + 0.5 * ((v - ret[mb]) ** 2).mean() - a.ent * dist.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
    it += 1
    if it % 20 == 0:
        print(f"  {a.game} {a.arm} N {a.N} it {it} steps {steps} ret100 {np.mean(rets) if rets else float('nan'):.2f} "
              f"eps {len(rets)} | {time.time()-t0:.0f}s", flush=True)
print(f"RESULT CONTROL minatar {a.game} {a.arm}{'' if a.arm=='cnn' else ' N '+str(a.N)} steps {steps} ret100 "
      f"{np.mean(rets):.2f} trained params {npar} fwd/step {fwd} lr {lr} ({a.minutes} min) | {time.time()-t0:.0f}s", flush=True)
