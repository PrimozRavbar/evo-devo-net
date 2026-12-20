"""Fast path (engineering only): the same distributions / statistics as the plain torch code."""
import math

import numpy as np
import pytest
import torch

from evo_devo_net.scale import fastk

from test_scale import _local_cheetah_cfg

pytestmark = pytest.mark.skipif(not fastk.HAVE_NUMBA, reason="numba not installed (the torch path is used)")


def _ks_2samp(a, b):
    """Two-sample Kolmogorov-Smirnov statistic and its asymptotic p-value."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    v = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, v, "right") / a.size - np.searchsorted(b, v, "right") / b.size).max()
    en = math.sqrt(a.size * b.size / (a.size + b.size))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, min(max(p, 0.0), 1.0)


def test_fast_csr_matches_dense_product_under_edits():
    rng = np.random.default_rng(0)
    B, N, K = 2, 300, 24
    E = torch.from_numpy(rng.random((B, N, K)) < 0.4)
    W = torch.randn(B, N, K) * E
    dst = torch.from_numpy(rng.integers(0, B * N, B * N * K))
    fc = fastk.FastCSR(E, dst, W, K)
    x = torch.randn(B * N)
    src = torch.arange(B * N * K) // K
    for it in range(40):                                                    # growth beyond the slack: rebuilds too
        E2, W2 = E.clone(), W.clone()
        rows = np.sort(rng.choice(B * N, 40, replace=False))
        for r in rows:
            b, i = divmod(int(r), N)
            k = rng.integers(0, K, 3)
            E2[b, i, k] = ~E2[b, i, k] if it % 2 else True
            W2[b, i] = (W2[b, i] + 0.1) * E2[b, i]
        fc.known = (W2, W2._version, E2, E2._version, rows.astype(np.int64)) if it % 3 else None
        fc.update(E2, W2)
        ref = torch.zeros(B * N, dtype=torch.float64).index_add_(0, dst, (W2 * E2).reshape(-1).double() * x.double()[src])
        assert torch.allclose(torch.mv(fc.matrix(), x).double(), ref, atol=1e-4)
        assert fc.A == int(E2.sum())
        assert np.array_equal(fc.cnt, np.bincount(dst[E2.reshape(-1)].numpy(), minlength=B * N))
        live = fastk.live_list(fc)
        assert torch.equal(live, E2.reshape(-1).nonzero().squeeze(1))
        E, W = E2, W2
    assert fc.rebuilds > 0


def _env(**kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = _local_cheetah_cfg(**kw).env
    env = CheetahEnv(cfg, 2, torch.device("cpu"), seed=0)
    env.reset(layout_seed=0)
    return env


def test_fused_credit_matches_torch_credit():
    env = _env()
    assert env._fast_ok()
    env._fast_forward()
    B, N, K = env.B, env.N, env.K
    BN = B * N
    g = torch.Generator().manual_seed(3)
    P, Q = torch.randn(2, BN, generator=g), torch.randn(2, BN, generator=g)
    dW = torch.randn(B, N, K, generator=g) * env.E
    zb = torch.randn(BN, generator=g)
    live = env.E.reshape(-1).nonzero().squeeze(1)
    own, dst = env.src[live], env.dst[live]
    z = (P[:, own] * Q[:, dst]).sum(0)
    st0 = {k: getattr(env, k).clone() for k in ("z_obs", "zb_sq", "zb_obs")}
    env._dW_acc, env._db_acc = dW.clone(), torch.zeros(B, N)
    env._local_credit(z, zb.clone(), live)
    ref = (env.credit.clone(), env.z_obs.clone(), env.earn_avg_d.clone(), env.zcorr)
    for k, v in st0.items():
        setattr(env, k, v.clone())
    env._dW_acc, env._db_acc = dW.clone(), torch.zeros(B, N)
    env._fcsr.fresh = False
    env._fcsr.last_rows = env._fcsr.all_rows
    env._local_credit_fast(P, Q, zb.clone())
    assert torch.allclose(env.credit, ref[0], rtol=1e-4, atol=1e-6)
    assert torch.allclose(env.z_obs, ref[1], rtol=1e-4, atol=1e-6)
    assert torch.allclose(env.earn_avg_d, ref[2], rtol=1e-4, atol=1e-5)
    assert abs(env.zcorr - ref[3]) < 1e-3
    assert float(env._dW_acc.abs().max()) == 0.0


def test_hebb_step_and_act_stats_match_torch():
    g = torch.Generator().manual_seed(0)
    B, N = 2, 50
    lq, lp, post, xf = (torch.randn(B * N, generator=g) for _ in range(4))
    dop, zb = torch.randn(B, generator=g), torch.randn(B * N, generator=g)
    rq, rp_ = 0.9 * lq + post, 0.9 * lp + xf
    rd = (dop[:, None] * rq.view(B, N)).view(-1)
    rz = zb + rd
    dlq = torch.empty(B * N)
    fastk.hebb_step(lq, lp, post, xf, dop, N, 0.9, zb, dlq)
    for a, b in ((lq, rq), (lp, rp_), (dlq, rd), (zb, rz)):
        assert torch.allclose(a, b, atol=1e-6)
    xa = torch.randn(10, B, N, generator=g)
    ix = torch.linspace(0, 9, 4).long()
    m, s, az = fastk.act_stats(xa, ix)
    zz = xa.permute(1, 2, 0)[..., ix]
    assert torch.allclose(m, xa.mean(0), atol=1e-6) and torch.allclose(s, xa.std(0), atol=1e-5)
    assert torch.allclose(az, (zz - zz.mean(-1, keepdim=True)) / (zz.std(-1, keepdim=True) + 1e-4), atol=1e-4)


def test_fast_act_samples_the_same_policy():
    """_act_latent_fast vs _act_latent on the same observation: the same op / target / value / latent distributions
    (KS on the sampled values, chi-square-like check on the categorical frequencies), and its logp equals the
    policy's evaluate() of the same actions."""
    from evo_devo_net.scale import ScaleMAPPO
    from evo_devo_net.scale.model import OP_SET_W
    cfg = _local_cheetah_cfg()
    cfg.model.edit_head = "latent"
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    env, m = algo.env, algo.model
    obs = env.reset(layout_seed=0)
    with torch.no_grad():                                                  # make SET_W likely: targets get sampled
        m.op_head.bias[OP_SET_W] += 3.0
    bi, ai = obs["awake"].nonzero(as_tuple=True)
    rk = obs.get("row_keys", ())
    sub = {k: (obs[k] if k in rk else obs[k][bi, ai]) for k in algo.agent_keys if k != "cand" and k in obs}
    sub["cand"] = env.fac_obs(bi, ai)
    sub["pooled"], sub["glob"] = obs["pooled"][bi], obs["glob"][bi]
    rows = torch.arange(min(8, bi.numel()))
    assert rows.numel() >= 2
    ob = {k: v[rows] for k, v in sub.items()}
    n = 3000
    rep = {k: (v.unsqueeze(0).expand(n, *v.shape).reshape(n * v.shape[0], *v.shape[1:]).contiguous()
               if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == rows.numel() else v) for k, v in ob.items()}
    torch.manual_seed(0)
    with torch.no_grad():
        o1, t1, u1, lp1, _ = m._act_latent(rep)
        o2, t2, u2, lp2, _ = m._act_latent_fast(rep)
        lpe, _, _ = m.evaluate(rep, o2, t2, u2)
    assert torch.allclose(lp2, lpe, atol=1e-3)
    R = rows.numel()
    n_target = n_value = 0
    for r in range(R):
        a1, a2 = o1.view(n, R)[:, r], o2.view(n, R)[:, r]
        c1, c2 = torch.bincount(a1, minlength=16).double() / n, torch.bincount(a2, minlength=16).double() / n
        assert (c1 - c2).abs().max() < 0.05
        for op in a1.unique():
            s1, s2 = (a1 == op), (a2 == op)
            if s1.sum() < 200 or s2.sum() < 200:
                continue
            if int(op) == OP_SET_W:
                d, p = _ks_2samp(t1.view(n, R)[:, r][s1], t2.view(n, R)[:, r][s2])
                assert p > 1e-3, (r, d, p)
                n_target += 1
            d, p = _ks_2samp(u1.view(n, R, -1)[:, r, 0][s1], u2.view(n, R, -1)[:, r, 0][s2])
            assert p > 1e-3, (r, int(op), d, p)
            n_value += 1
            d, p = _ks_2samp(u1.view(n, R, -1)[:, r, -1][s1], u2.view(n, R, -1)[:, r, -1][s2])
            assert p > 1e-3, (r, int(op), d, p)
    assert n_target > 0 and n_value > 0, (n_target, n_value)
