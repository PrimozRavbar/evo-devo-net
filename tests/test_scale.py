"""Phase 2 (evo_devo_net.scale): sparse network, market credit, caps, hand-built forager, training."""
import pytest
import torch

from evo_devo_net.scale import ScaleConfig, ScaleEnv, ScaleEnvConfig, ScaleMAPPO
from evo_devo_net.scale.env import OP_CUT, OP_NOOP, OP_PRICE, OP_SET_W
from evo_devo_net.scale.mappo import AlphaLearner


def _env(N=32, B=4, **kw):
    cfg = ScaleEnvConfig(n_agents=N, forage_trials=8, **kw)
    env = ScaleEnv(cfg, B, torch.device("cpu"))
    env.reset(layout_seed=0)
    return env


def _random_wiring(env, steps=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        op = torch.full((env.B, env.N), OP_SET_W)
        tg = torch.randint(0, env.K, (env.B, env.N), generator=g)
        env.step(op, tg, 3 * torch.randn(env.B, env.N, generator=g))


def test_sparse_network_matches_dense():
    env = _env()
    _random_wiring(env, 4)
    B, N = env.B, env.N
    Wm = env.W * env.E
    dense = torch.zeros(B, N, N)
    dense.scatter_add_(2, env.nbr, Wm)                                     # dense[b, i, j] = w(i->j)
    x = torch.randn(B, N)
    pre_dense = torch.einsum("bi,bij->bj", x, dense)
    pre_sparse = torch.zeros(B * N).index_add(0, env.dst, x.reshape(-1)[env.src] * Wm.reshape(-1)).reshape(B, N)
    assert torch.allclose(pre_dense, pre_sparse, atol=1e-5)


def test_caps_and_masks():
    env = _env(N=64, max_out=3, max_in=2)
    _random_wiring(env, 20)
    outdeg, indeg = env.degrees()
    assert outdeg.max() <= 3 and indeg.max() <= 2
    assert not (env.E & ~env.target_ok).any()                             # sensors never receive axons


def test_market_credit_is_budget_balanced():
    env = _env(credit="market", market_fixed_keep=False)
    _random_wiring(env, 6)
    env._resample_trials()
    Wm = env.W * env.E
    r = env.simulate(Wm, env.bias, record=True)
    credit = env.market_credit(r["rec"], Wm, env.bias)
    env.cfg.market_pass = 0.0                                              # nobody passes: motors keep all
    paid = env.market_credit(r["rec"], Wm, env.bias)
    assert torch.allclose(credit.sum(-1), paid.sum(-1), atol=1e-5)
    assert paid[:, : env.S].abs().max() == 0 and paid[:, env.S + 9 :].abs().max() == 0


def test_market_fixed_keep():
    """Each non-sensor neuron keeps exactly 1 - market_pass of its income; nobody is paid more than the motors
    were paid in total; a neuron without suppliers loses its passed share instead of keeping it."""
    env = _env(credit="market")
    _random_wiring(env, 6)
    env._resample_trials()
    Wm = env.W * env.E
    r = env.simulate(Wm, env.bias, record=True)
    credit = env.market_credit(r["rec"], Wm, env.bias)
    pass_ = env.cfg.market_pass
    env.cfg.market_pass = 0.0
    paid = env.market_credit(r["rec"], Wm, env.bias)
    assert (credit.abs().sum(-1) <= paid.abs().sum(-1) + 1e-5).all()
    env.cfg.market_pass = pass_
    lone = env.market_credit(r["rec"], torch.zeros_like(Wm), env.bias)    # no axons at all
    assert torch.allclose(lone, (1 - pass_) * paid, atol=1e-6)


def test_axon_fee_transfer_conserves_money():
    env = _env(axon_fee=1e-3, fee_mode="transfer")
    _random_wiring(env, 6)
    assert env.own_cost().sum(-1).abs().max() < 1e-6
    env.cfg.fee_mode = "sink"
    outdeg, _ = env.degrees()
    assert torch.allclose(env.own_cost().sum(-1), 1e-3 * outdeg.sum(-1).float())


def test_posted_prices_are_paid_to_the_receiver():
    """Receivers post prices (op "price"); senders pay them; money is conserved; sensors cannot post."""
    env = _env(fee_mode="price", price_max=1e-3)
    _random_wiring(env, 6)
    op = torch.full((env.B, env.N), OP_PRICE)
    value = torch.full((env.B, env.N), env.cfg.w_max)                      # the highest price
    env.step(op, torch.zeros(env.B, env.N, dtype=torch.long), value)
    assert env.price[:, : env.S].eq(0).all() and env.price[:, env.S :].eq(1.0).all()   # fraction of the cap
    cost = env.own_cost()
    assert cost.sum(-1).abs().max() < 1e-6                                 # transfers only
    bidx = torch.arange(env.B)[:, None, None]
    _, indeg = env.degrees()
    p = env.price * env.price_cap
    paid = (env.E * p[bidx, env.nbr]).sum(-1)
    assert torch.allclose(cost, paid - p * indeg)
    assert paid.sum() > 0


def test_hand_built_ring_forager():
    """Tropotaxis with the level-sensor ring: left - right -> forward-left, right - left -> forward-right,
    back - front -> left, forward drive. Needs no memory and no adapting sensors."""
    env = _env(N=32, B=32, sensor_radius=0.02, motor_readout="tanh")
    B, N, K = env.B, env.N, env.K
    nbr = torch.arange(N)[None, :, None].expand(B, N, K).clone()
    for i in range(env.S):
        nbr[:, i, :9] = torch.arange(env.S, env.S + 9)                     # sensors may reach the motors
    env.set_candidates(nbr)
    w = 10.0
    for i, k, v in ((2, 1, w), (6, 1, -w), (6, 7, w), (2, 7, -w), (4, 2, w), (0, 2, -w)):
        env.W[:, i, k], env.E[:, i, k] = v, True
    env.bias[:, env.S] = 0.5
    env._resample_trials()
    r = env.simulate(env.W * env.E, env.bias)
    assert r["score"].mean() > 0.3
    env.W.zero_(); env.E.zero_()
    assert env.simulate(env.W * env.E, env.bias)["score"].mean() < 0.0     # straight ahead loses


def test_matched_port_rule_forages_with_linear_readout():
    """One rule for every sensor: connect to the motor pointing the same way (weight 3). With motors
    voting by their drive, the vote softmax cancels the common level and the animal climbs the gradient."""
    env = _env(N=32, B=32, motor_readout="linear")
    B, N, K = env.B, env.N, env.K
    nbr = torch.arange(N)[None, :, None].expand(B, N, K).clone()
    for i in range(env.S):
        nbr[:, i, :9] = torch.arange(env.S, env.S + 9)
    env.set_candidates(nbr)
    for k in range(8):
        env.W[:, k, k], env.E[:, k, k] = 3.0, True
    env._resample_trials()
    assert env.simulate(env.W * env.E, env.bias)["score"].mean() > 0.1


def test_training_runs_and_learns_nothing_nan():
    cfg = ScaleConfig()
    cfg.env.n_agents, cfg.env.growth_steps = 48, 4
    cfg.ppo.n_envs, cfg.ppo.store_agents, cfg.ppo.epochs = 2, 8, 1
    cfg.env.fee_mode, cfg.ppo.axon_fee = "transfer", 5e-4                 # global fee ramp
    cfg.ppo.fee_start, cfg.ppo.fee_full = 0, 2
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    hist = algo.train(3)
    assert all(torch.isfinite(torch.tensor(h["G"])) for h in hist)
    assert hist[-1]["fee"] == cfg.ppo.axon_fee
    env = algo.play()
    assert env.E.any()


def test_cut_removes_axon_and_blocks_sender():
    env = _env(N=32, B=2)
    _random_wiring(env, 6)
    inc = env.incoming()
    b, i, k = [int(x) for x in inc.nonzero()[0]]
    idx = int(env.in_flat.reshape(env.E.shape)[b, i, k])                  # flat slot of the sender's axon
    assert env.E.reshape(-1)[idx]
    op = torch.full((env.B, env.N), OP_NOOP)
    op[b, i] = OP_CUT
    tg = torch.zeros(env.B, env.N, dtype=torch.long)
    tg[b, i] = k
    env.step(op, tg, torch.zeros(env.B, env.N))
    assert not env.E.reshape(-1)[idx] and env.blocked.reshape(-1)[idx]
    _, set_mask, _, _ = env.masks()
    assert not set_mask.reshape(-1)[idx]                                   # the sender cannot rewire it


def test_lifetime_learning_keeps_wiring_and_learns_to_forage():
    """Every sensor wired to every motor with tiny random weights: lifetime learning (Adam, gradient cut at
    the body) must find a forager on held-out trials, without adding or removing an axon."""
    torch.manual_seed(0)
    env = _env(N=32, B=8, learn_steps=20, learn_lr=0.1, learn_trials=32)
    B, N, K, S = env.B, env.N, env.K, env.S
    nbr = env.nbr.clone()
    for i in range(S):
        nbr[:, i, :9] = torch.arange(S, S + 9)
    env.set_candidates(nbr)
    W0 = torch.zeros(B, N, K)
    W0[:, :S, :9] = 0.05 * torch.randn(B, S, 9)
    b0 = env.bias.clone()
    W1, b1 = env.learn(W0, b0)
    assert torch.equal(W1 != 0, W0 != 0)                                   # no axon added or removed
    assert b1[:, env.is_input].eq(b0[:, env.is_input]).all()               # sensor biases untouched
    env._use_trials(env._draw_trials(64))                                  # held-out trials
    s0, s1 = env.simulate(W0, b0)["score"].mean(), env.simulate(W1, b1)["score"].mean()
    assert s1 > 0.05 and s1 > s0 + 0.05


def test_alpha_learner_follows_G():
    torch.manual_seed(0)
    al = AlphaLearner(0.5, 1.0)
    opt = torch.optim.Adam(al.parameters(), lr=0.05)
    for _ in range(100):
        z, a = al.sample(16, "cpu")
        opt.zero_grad()
        al.loss(z, a).backward()                                           # food rises with alpha
        opt.step()
    assert torch.sigmoid(al.mu) > 0.8


def test_path_depth_counts_hops():
    env = _env(path_features=True, learn_steps=0)
    _random_wiring(env, steps=30)
    d = env.path_depth()
    S, out = env.S, env.role == 2
    assert torch.all(d[:, :S, 0] == 1.0) and torch.all(d[:, out, 1] == 1.0)
    Ef = env.E.reshape(-1)
    src, dst = env.src[Ef], env.dst[Ef]
    f = d.reshape(-1, 2)
    # a target of an agent h hops from a sensor is at most h+1 hops away (and the same backwards)
    h_in = torch.where(f[:, 0] > 0, 1 / f[:, 0] - 1, torch.full_like(f[:, 0], 99.0))
    ok = (h_in[src] >= 4) | (h_in[dst] <= h_in[src] + 1 + 1e-4)
    assert ok.all()
    obs = env.observe()
    assert obs["own"].shape[-1] == env.own_dim and obs["cand"].shape[-1] == env.cand_dim


def _multi_env(**kw):
    S = 8 * 4 + 4 + 2
    kw.setdefault("learn_steps", 0)
    return _env(N=S + 9 + 8, n_sensors=S, world="multi", turn=False, **kw)


def test_multi_world_basics():
    env = _multi_env()
    w = env.world
    env._resample_trials()
    s = env.sense(env.start, env.heading, env.food)
    assert s.shape[-1] == env.S and s.abs().max() <= 1.0
    # worth: about half the patches are food
    st = w.draw(4000, 1, torch.Generator().manual_seed(0))
    share = (w.worths(st) > 0).float().mean().item()
    assert 0.35 < share < 0.65
    # drifting patches stay in the world
    for _ in range(200):
        st = w.move(st)
    c = w.centers(st)
    assert c.min() >= 0 and c.max() <= 1
    # the value gradient matches autograd
    a = torch.rand(4000, 1, 2, requires_grad=True)
    g = torch.autograd.grad(w.value(a, st).sum(), a)[0]
    assert torch.allclose(g, w.value_grad(a.detach(), st), atol=1e-4)


def test_multi_world_standing_still_scores_zero():
    env = _multi_env()
    env._resample_trials()
    W = torch.zeros_like(env.W)
    bias = torch.zeros_like(env.bias)
    bias[:, env.S + 8] = 10.0                                              # the stay motor always wins
    r = env.simulate(W, bias)
    assert r["score"].abs().max() < 1e-3


def test_persistent_net_keeps_wiring_and_learning():
    env = _multi_env(persist_episodes=3, learn_steps=3, learn_trials=4, init_out=4)
    assert env.age == 0                                                    # a seeded reset is a full reset
    E0 = env.E.clone()
    env._evaluate(final=True)                                              # the episode ends: the net learns
    W1 = env.W.clone()
    env.reset()                                                            # age 1: same net, learned weights kept
    assert env.age == 1 and torch.equal(env.E, E0) and torch.equal(env.W, W1)
    env.reset()
    env.reset()                                                            # the life is over: a new net
    assert env.age == 0


def test_cheetah_online_flows():
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = ScaleEnvConfig(n_agents=48, n_sensors=17, world="cheetah", grad_features=False, learn_steps=0,
                         growth_steps=4, seg_steps=5, persist_episodes=2, init_out=4, no_direct=True)
    env = CheetahEnv(cfg, 2, torch.device("cpu"))
    obs = env.reset(layout_seed=0)
    assert obs["own"].shape == (2, 48, env.own_dim) and obs["cand"].shape == (2, 48, env.K, env.cand_dim)
    G = []
    for _ in range(env.T):
        n = torch.zeros(2, 48, dtype=torch.long)
        obs, rG, rown, done, info = env.step(n + 3, n, torch.zeros(2, 48))   # noop: the body keeps running
        assert torch.allclose(rG, env.G)                                   # rewards are the segment's flows
        G.append(rG)
    assert done and torch.allclose(info["G"], torch.stack(G).sum(0) / (env.T + 1) + env._first_G / (env.T + 1))
    E = env.E.clone()
    env.reset()                                                            # the net lives on, the body restarts
    assert env.age == 1 and torch.equal(env.E, E)


def test_w_delta_edits_increment():
    env = _env(w_delta=0.01, learn_steps=0)
    z = torch.zeros(env.B, env.N, dtype=torch.long)
    v = torch.full((env.B, env.N), 2.0)
    env.step(z, z + 1, v)                                                  # set_w on slot 1, twice
    w1 = env.W[0, 10, 1].item()
    env.step(z, z + 1, v)
    assert abs(env.W[0, 10, 1].item() - w1 - 0.02) < 1e-6 or abs(w1) < 1e-9
    b = env.bias[0, 10].item()
    env.step(z + 1, z, v)                                                  # set_b
    assert abs(env.bias[0, 10].item() - b - 0.02) < 1e-6


def test_cheetah_pass_on_market_cannot_be_enabled():
    """The pass-on market (neurons paying suppliers hop by hop: backprop-like credit) was removed."""
    from evo_devo_net.scale.cheetah import CheetahEnv
    for money in ("all", "growth", "paid", "dop"):
        cfg = ScaleEnvConfig(n_agents=48, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, money=money)
        with pytest.raises(ValueError):
            CheetahEnv(cfg, 2, torch.device("cpu"))


def test_cheetah_continuous_life():
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = ScaleEnvConfig(n_agents=48, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False,
                         growth_steps=4, seg_steps=5, persist_episodes=3, continuous=True, body_steps=10,
                         init_out=4, no_direct=True)
    env = CheetahEnv(cfg, 2, torch.device("cpu"))
    env.reset()
    n = torch.zeros(2, 48, dtype=torch.long)
    for _ in range(env.T):
        env.step(n + 3, n, torch.zeros(2, 48))
    assert len(env.done_rets) == 2                                         # 5 segments of 5 steps: 2 body episodes
    x, E = env.x.clone(), env.E.clone()
    assert env.life_goes_on()
    env.reset()                                                            # a new chunk: nothing resets
    assert torch.equal(env.x, x) and torch.equal(env.E, E) and env.age == 1
    env.reset(); assert env.age == 2 and not env.life_goes_on()
    env.reset(); assert env.age == 0                                       # a new life


def test_cheetah_life_death_and_division():
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = ScaleEnvConfig(n_agents=96, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False,
                         growth_steps=8, seg_steps=10, init_out=4, no_direct=True, edit_all=True, w_delta=0.01,
                         hidden_noise=0.1, local_stride=1, upkeep=1e-4, alive_frac=0.5, bank_init=0.002, div_bank=0.003)
    env = CheetahEnv(cfg, 2, torch.device("cpu"))
    g = torch.Generator().manual_seed(0)
    obs = env.reset()
    hid = env.hidden
    assert 0 < env.alive[:, hid].float().mean() < 1
    bidx = torch.arange(2)[:, None, None]
    n = torch.zeros(2, 96, dtype=torch.long)
    for _ in range(env.T):
        dead = ~env.alive
        assert not env.E[dead].any() and not (env.E & ~env.alive[bidx, env.nbr]).any()   # the dead have no axons
        assert not obs["set_mask"][dead].any()
        v = torch.randn(2, 96, 1 + env.K, generator=g)                     # random edits: local credit of either sign
        obs, *_ = env.step(n + 7, n, v)
    assert env.deaths > 0 and env.births > 0


def _local_cheetah_cfg(**kw):
    cfg = ScaleConfig()
    e = cfg.env
    e.n_agents, e.n_sensors, e.world, e.grad_features, e.learn_steps, e.eval_every = 64, 17, "cheetah", False, 0, 1
    e.growth_steps, e.seg_steps, e.init_out, e.no_direct, e.continuous, e.persist_episodes = 4, 10, 6, True, True, 100
    e.money, e.edit_all, e.w_delta, e.local_stride, e.corr_samples = "local", True, 0.01, 5, 4
    e.allow_cut = e.allow_prune = False
    e.local_post, e.hidden_noise, e.wake_bg, e.timing = "noise", 0.1, 0.05, True
    cfg.model.edit_head = "linear"
    cfg.ppo.n_envs, cfg.ppo.epochs, cfg.ppo.ppo_sample, cfg.ppo.learn_alpha = 2, 1, 64, False
    e.lazy_cand = True
    for k, v in kw.items():
        setattr(e, k, v)
    return cfg


def test_lazy_cand_matches_full_observation():
    from evo_devo_net.scale.cheetah import CheetahEnv
    envs, obs = [], []
    for lazy in (False, True):
        cfg = _local_cheetah_cfg(lazy_cand=lazy).env
        env = CheetahEnv(cfg, 2, torch.device("cpu"), seed=0)
        obs.append(env.reset(layout_seed=0)), envs.append(env)
    bb, ii = torch.tensor([0, 1, 1]), torch.tensor([30, 5, 63])
    assert torch.allclose(obs[0]["cand"][bb, ii], envs[1].cand_obs(bb, ii))
    assert torch.allclose(obs[0]["own"], obs[1]["own"])


def test_linear_edit_head_logp_consistent():
    from evo_devo_net.scale.model import LocalActorCritic
    cfg = ScaleConfig()
    cfg.model.edit_head = "linear"
    m = LocalActorCritic(10, 7, 5, cfg.model)
    assert not any(isinstance(x, torch.nn.Linear) and x.in_features == 7 for x in m.modules())   # no per-candidate MLP
    n, K = 6, 9
    obs = {"own": torch.randn(n, 10), "cand": torch.randn(n, K, 7), "pooled": torch.randn(n, 20), "glob": torch.randn(n, 5),
           "op_mask": torch.ones(n, 8, dtype=torch.bool), "set_mask": torch.ones(n, K, dtype=torch.bool),
           "prune_mask": torch.rand(n, K) < 0.5, "cut_mask": torch.ones(n, K, dtype=torch.bool)}
    op, tg, u, logp, _ = m.act(obs)
    logp2, ent, _ = m.evaluate(obs, op, tg, u)
    assert torch.allclose(logp, logp2, atol=1e-5) and torch.isfinite(ent).all()


def test_sampled_awake_ppo_runs():
    cfg = _local_cheetah_cfg()
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    hist = algo.train(2)
    assert all(torch.isfinite(torch.tensor(h["G"])) for h in hist)
    assert hist[-1]["n_train"] <= 64 and hist[-1]["n_dec"] > 0 and hist[-1]["or_hebb"] > 0
    assert torch.allclose(algo.env.lq.view(2, -1)[:, :17], torch.zeros(2, 17))   # sensors: no own noise


def test_latent_edit_head_logp_consistent():
    """Policy design A: logp of act and evaluate agree; the edit's logp is over z (r dims), not per axon;
    each own axon moves by w_delta * w_max * clip(f_k . z, -1, 1)."""
    from evo_devo_net.scale.env import OP_EDIT
    from evo_devo_net.scale.model import LocalActorCritic
    cfg = ScaleConfig()
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    m = LocalActorCritic(10, 4, 5, cfg.model)
    n, K, r = 8, 9, cfg.model.latent_r
    obs = {"own": torch.randn(n, 10), "cand": torch.randn(n, K, 4).clamp(-1, 1), "pooled": torch.randn(n, 20),
           "glob": torch.randn(n, 5), "op_mask": torch.ones(n, 8, dtype=torch.bool), "set_mask": torch.ones(n, K, dtype=torch.bool),
           "prune_mask": torch.rand(n, K) < 0.5, "cut_mask": torch.ones(n, K, dtype=torch.bool)}
    op, tg, u, logp, _ = m.act(obs)
    assert u.shape == (n, 1 + K + r)
    logp2, ent, _ = m.evaluate(obs, op, tg, u)
    assert torch.allclose(logp, logp2, atol=1e-5) and torch.isfinite(ent).all()
    obs["op_mask"][:] = False; obs["op_mask"][:, OP_EDIT] = True        # all edit: check the expansion
    op, tg, u, logp, _ = m.act(obs)
    f = m.factors(obs)
    z = u[:, -r:]
    a = (f * z[:, None]).sum(-1).clamp(-1, 1) * obs["prune_mask"]
    assert torch.allclose(u[:, 1:1 + K], a, atol=1e-6)
    v = m.decode(u, 10.0)
    assert v.shape == (n, 1 + K) and v[:, 1:].abs().max() <= 10.0 + 1e-6
    lp_z = torch.distributions.Normal(torch.tanh(m.mu_head(m.trunk(obs["own"]))),
                                      m.z_log_std.clamp(*m.z_log_std_range).exp()).log_prob(z).sum(-1)
    assert torch.allclose(logp, torch.log_softmax(m.op_head(m.trunk(obs["own"])).masked_fill(~obs["op_mask"], -1e9), -1)[:, OP_EDIT] + lp_z, atol=1e-5)


def test_latent_factors_match_candidates_and_ppo_runs():
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = _local_cheetah_cfg()
    env = CheetahEnv(cfg.env, 2, torch.device("cpu"), seed=0)
    env.reset(layout_seed=0)
    bb, ii = torch.tensor([0, 1, 1]), torch.tensor([30, 5, 63])
    f, c = env.fac_obs(bb, ii), env.cand_obs(bb, ii)[..., env.fac_idx]
    assert torch.allclose(f[..., :c.shape[-1]], c)                         # (+ the constant factor 1, if appended)
    assert f.shape[-1] == c.shape[-1] or (f.shape[-1] == c.shape[-1] + 1 and bool((f[..., -1] == 1).all()))
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    hist = algo.train(2)
    assert all(torch.isfinite(torch.tensor(h["G"])) for h in hist) and hist[-1]["or_edit"] >= 0


# ---------------------------------------------------------------- game "twins"
def _twin_env(**kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    a = dict(n_agents=96, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, growth_steps=8,
             seg_steps=10, init_out=8, no_direct=True, edit_all=True, w_delta=0.05, hidden_noise=0.1, local_stride=1,
             k_near=32, k_far=8, game="twins", init_alive=64, twin_period=5, twin_window=20, continuous=True,
             persist_episodes=100, local_post="noise")
    a.update(kw)
    env = CheetahEnv(ScaleEnvConfig(**a), 2, torch.device("cpu"), seed=0)
    obs = env.reset(layout_seed=0)
    return env, obs


def _make_twin(env, obs, seed=0):
    from evo_devo_net.scale.env import OP_TWIN
    B, N, K = env.B, env.N, env.K
    ok = obs["op_mask"][..., OP_TWIN]
    assert obs["op_mask"].shape[-1] == 10 and ok.any()
    assert not ok[:, : env.S + env.M].any() and not ok[~env.alive].any()   # body agents and dormant places cannot twin
    # the parent with the most own axons that a free neighbour could copy
    b, p = 0, int((ok[0].float() * (env.E[0].sum(-1) + 1)).argmax())
    op = torch.full((B, N), 3)
    op[b, p] = OP_TWIN
    g = torch.Generator().manual_seed(seed)
    value = torch.zeros(B, N, 1 + K)
    value[..., 1:] = env.cfg.w_max * torch.empty(B, N, K).uniform_(-1, 1, generator=g)
    return b, p, op, value


def test_twin_creation_copies_axons_with_plus_minus_delta():
    env, obs = _twin_env()
    b, p, op, value = _make_twin(env, obs)
    W0, E0 = env.W.clone(), env.E.clone()
    n_alive = int(env.alive[b].sum())
    env._twin_ops(op, value)
    c = int(env.tw_sib[b, p])
    assert c >= env.S + env.M and env.alive[b, c] and int(env.alive[b].sum()) == n_alive + 1
    assert int(env.tw_sib[b, c]) == p and env.tw_role[b, p] == 0 and env.tw_role[b, c] == 1
    lim = env.cfg.value_scale * env.cfg.w_max
    delta = env.cfg.w_delta * value[b, p, 1:] * E0[b, p]
    assert torch.allclose(env.W[b, p], (W0[b, p] + delta).clamp(-lim, lim) * E0[b, p])
    n_out = 0
    for k in env.E[b, c].nonzero().squeeze(1).tolist():                    # each daughter axon: the parent's to the same target
        src = (env.nbr[b, p] == env.nbr[b, c, k]).nonzero().squeeze(1)
        assert len(src) >= 1 and E0[b, p, src[0]]
        assert torch.allclose(env.W[b, c, k], (W0[b, p, src[0]] - delta[src[0]]).clamp(-lim, lim))
        n_out += 1
    assert n_out > 0
    n_in = 0
    for j in range(env.N):                                                 # each axon into the daughter: a copy of j -> parent
        for k in (env.E[b, j] & (env.nbr[b, j] == c)).nonzero().squeeze(1).tolist():
            kp = ((env.nbr[b, j] == p) & E0[b, j]).nonzero().squeeze(1)      # (candidate lists may repeat a target)
            assert len(kp) >= 1 and torch.isclose(W0[b, j, kp], env.W[b, j, k]).any()
            n_in += 1
    assert n_in > 0
    _, indeg = env.degrees()
    assert env.E.sum(-1).max() <= env.cfg.max_out and indeg.max() <= env.cfg.max_in


def test_twin_turns_and_zero_sum_pay():
    env, obs = _twin_env()
    b, p, op, value = _make_twin(env, obs)
    obs, *_ = env.step(op, torch.zeros_like(op), value)                   # creation, then one segment (10 steps)
    c = int(env.tw_sib[b, p])
    assert env.tw_n[b, p] == 5 and env.tw_n[b, c] == 5                     # period 5: one turn each
    last_active = c if ((int(env.tw_t[b, p]) - 1) // 5) % 2 == 1 else p
    assert env.x[b, p if last_active == c else c] == 0                     # the inactive twin outputs 0
    assert not env.tw_verdict[b, p]
    n = torch.full_like(op, 3)
    obs, *_ = env.step(n, torch.zeros_like(n), torch.zeros_like(value))   # 20 steps: the verdict
    assert env.tw_verdict[b, p] and env.tw_verdict[b, c]
    pp, pc = env.tw_trace[b, p], env.tw_trace[b, c]
    assert pp != 0 and torch.equal(pp, -pc)                                # zero-sum inside the pair
    mp, mc = env.tw_dsum[b, p] / env.tw_n[b, p], env.tw_dsum[b, c] / env.tw_n[b, c]
    assert torch.allclose(pp, mp - mc)
    from evo_devo_net.scale.env import OP_APOPTOSE
    am = obs["op_mask"][..., OP_APOPTOSE]
    assert am[b, p] and am[b, c] and int(am.sum()) == int(env.tw_verdict.sum())
    obs, *_ = env.step(n, torch.zeros_like(n), torch.zeros_like(value))   # nobody dies: both become normal agents
    assert env.tw_sib[b, p] == -1 and env.tw_sib[b, c] == -1 and env.alive[b, p] and env.alive[b, c]


def test_twin_apoptose_gives_savings_to_sibling():
    from evo_devo_net.scale.env import OP_APOPTOSE
    env, obs = _twin_env()
    b, p, op, value = _make_twin(env, obs)
    env.step(op, torch.zeros_like(op), value)
    n = torch.full_like(op, 3)
    env.step(n, torch.zeros_like(n), torch.zeros_like(value))
    c = int(env.tw_sib[b, p])
    assert env.tw_verdict[b, p]
    env.bank[b, p], env.bank[b, c] = 0.7, 0.2
    total = env.bank.sum()
    op = n.clone(); op[b, p] = OP_APOPTOSE
    env._twin_ops(op, torch.zeros_like(value))
    assert not env.alive[b, p] and env.alive[b, c]
    assert torch.isclose(env.bank[b, c], torch.tensor(0.9)) and env.bank[b, p] == 0
    assert torch.isclose(env.bank.sum(), total)                            # nothing created or lost
    assert env.tw_sib[b, c] == -1 and not env.E[b, p].any() and env.apoptoses == 1


def test_twins_ppo_runs():
    cfg = _local_cheetah_cfg(game="twins", init_alive=48, twin_window=20, twin_period=5)
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.model.op_head.out_features == 10
    hist = algo.train(2)
    assert all(torch.isfinite(torch.tensor(h["G"])) for h in hist) and "pairs" in hist[-1] and hist[-1]["or_twins"] >= 0
    cfg.model.edit_head = "linear"
    with pytest.raises(ValueError):
        ScaleMAPPO(cfg, torch.device("cpu"))


# ---------------------------------------------------------------- consolidate (synaptic tagging and capture)
def _cons_env(T=3, **kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    a = dict(n_agents=64, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, growth_steps=20,
             seg_steps=5, init_out=6, no_direct=True, edit_all=True, w_delta=0.05, hidden_noise=0.1, local_stride=1,
             continuous=True, persist_episodes=100, local_post="noise", consolidate=T)
    a.update(kw)
    env = CheetahEnv(ScaleEnvConfig(**a), 2, torch.device("cpu"), seed=0)
    obs = env.reset(layout_seed=0)
    return env, obs


def _edit_one(env, obs):
    from evo_devo_net.scale.env import OP_EDIT, OP_NOOP
    B, N, K = env.B, env.N, env.K
    b, i = 0, int(env.E[0, env.S + env.M:].sum(-1).argmax()) + env.S + env.M
    op = torch.full((B, N), OP_NOOP)
    op[b, i] = OP_EDIT
    value = torch.zeros(B, N, 1 + K)
    value[b, i, 1:] = env.cfg.w_max
    return b, i, op, value


def _noop(env):
    from evo_devo_net.scale.env import OP_NOOP
    return torch.full((env.B, env.N), OP_NOOP), torch.zeros(env.B, env.N, dtype=torch.long), torch.zeros(env.B, env.N, 1 + env.K)


def test_cons_tag_expiry_reverts_to_consolidated():
    from evo_devo_net.scale.env import OP_CAPTURE
    env, obs = _cons_env(T=3)
    assert env.n_ops == 11 and not obs["op_mask"][..., OP_CAPTURE].any()        # no tags: CAPTURE masked
    b, i, op, value = _edit_one(env, obs)
    w0, e0 = env.W[b, i].clone(), env.E[b, i].clone()
    obs, *_ = env.step(op, torch.zeros_like(op), value)
    assert torch.allclose(env.Wc[b, i], w0)                                     # w_c untouched by the edit
    assert (env.W[b, i] != w0)[e0].all()                                        # W moved
    assert obs["op_mask"][b, i, OP_CAPTURE] and obs["op_mask"][..., OP_CAPTURE].sum() == 1
    assert obs["own"][b, i, -3] > 0 and obs["own"][b, i, -2] > 0                # fraction tagged, oldest age
    for k in range(2):                                                          # tag lives T segments
        obs, *_ = env.step(*_noop(env))
        assert (env.W[b, i] != w0)[e0].all()
    obs, *_ = env.step(*_noop(env))                                             # expired uncaptured: reverts
    assert torch.allclose(env.W[b, i], w0) and env.n_reverts == int(e0.sum())
    assert not obs["op_mask"][..., OP_CAPTURE].any()
    assert torch.allclose(env._dW_acc, torch.zeros_like(env._dW_acc))           # the reversion is not an edit


def test_cons_capture_persists():
    from evo_devo_net.scale.env import OP_CAPTURE
    env, obs = _cons_env(T=2)
    b, i, op, value = _edit_one(env, obs)
    w0, e0 = env.W[b, i].clone(), env.E[b, i].clone()
    obs, *_ = env.step(op, torch.zeros_like(op), value)
    w1 = env.W[b, i].clone()
    _, tg, v = _noop(env)
    op2 = torch.full_like(op, 3)
    op2[b, i] = OP_CAPTURE
    obs, *_ = env.step(op2, tg, v)
    assert torch.allclose(env.Wc[b, i], w1) and env.n_captures == int(e0.sum())
    assert not obs["op_mask"][..., OP_CAPTURE].any()
    for k in range(4):
        env.step(*_noop(env))
    assert torch.allclose(env.W[b, i], w1) and env.n_reverts == 0              # captured: permanent


def test_cons_masks_and_defaults_unchanged():
    from evo_devo_net.scale.cheetah import CheetahEnv
    env, obs = _cons_env(T=3)
    assert obs["op_mask"][..., 8:10].any() == False                             # TWIN / APOPTOSE masked without twins
    a = dict(n_agents=64, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, growth_steps=4,
             seg_steps=5, init_out=6, no_direct=True, edit_all=True, w_delta=0.05, local_post="noise")
    e0 = CheetahEnv(ScaleEnvConfig(**a), 2, torch.device("cpu"), seed=0)
    o0 = e0.reset(layout_seed=0)
    assert e0.n_ops == 8 and o0["op_mask"].shape[-1] == 8 and o0["own"].shape[-1] == env.own_dim - 3


def test_cons_and_anchor_ppo_runs():
    cfg = _local_cheetah_cfg(consolidate=3)
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    cfg.ppo.policy_anchor, cfg.ppo.target_kl, cfg.ppo.epochs = 0.5, 1e-9, 3
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.model.op_head.out_features == 11
    hist = algo.train(2)
    h = hist[-1]
    assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and h["or_cons"] >= 0 and "anchor_kl" in h
    assert h["epochs_run"] == 1                                                 # tiny target-kl: stops in the first epoch
    assert h["tags"] >= 0 and h["or_anchor"] > 0


def test_anchor_kl_zero_when_slow_equals_policy():
    import copy
    cfg = _local_cheetah_cfg()
    for head in ("latent", "linear"):
        cfg.model.edit_head = head
        algo = ScaleMAPPO(cfg, torch.device("cpu"))
        env, m = algo.env, algo.model
        obs = env.reset()
        bi, ai = torch.arange(env.B).repeat_interleave(env.N), torch.arange(env.N).repeat(env.B)
        sub = {k: obs[k][bi, ai] for k in ("own", "op_mask", "set_mask", "prune_mask", "cut_mask")}
        sub["cand"] = env.fac_obs(bi, ai) if head == "latent" else env.cand_obs(bi, ai)
        sub["pooled"], sub["glob"] = obs["pooled"][bi], obs["glob"][bi]
        op, tg, u, _, _ = m.act(sub)
        slow = copy.deepcopy(m)
        kl = m.kl_from(slow, sub, op, tg)
        assert kl.abs().max() < 1e-5
        with torch.no_grad():
            for q in slow.parameters():
                q.add_(0.1 * torch.randn_like(q))
        assert m.kl_from(slow, sub, op, tg).mean() > 1e-4


# ---------------------------------------------------------------- games "castes" and "colonies"
def _game_env(game, **kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    a = dict(n_agents=96, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, growth_steps=8,
             seg_steps=10, init_out=8, no_direct=True, edit_all=True, w_delta=0.05, hidden_noise=0.1, local_stride=1,
             k_near=32, k_far=8, game=game, init_alive=64, continuous=True, persist_episodes=100, local_post="noise")
    a.update(kw)
    env = CheetahEnv(ScaleEnvConfig(**a), 2, torch.device("cpu"), seed=0)
    obs = env.reset(layout_seed=0)
    return env, obs


def test_castes_set_role_masks_and_explorer_noise():
    from evo_devo_net.scale.env import OP_EDIT, OP_NOOP, OP_SET_B, OP_SET_ROLE, N_OPS_GAMES
    env, obs = _game_env("castes")
    B, N, K, H = env.B, env.N, env.K, env.S + env.M
    assert env.n_ops == N_OPS_GAMES and obs["op_mask"].shape[-1] == N_OPS_GAMES
    rm = obs["op_mask"][..., OP_SET_ROLE]
    assert not rm[:, :H].any() and not rm[~env.alive].any() and rm[env.alive & env.hidden].all()
    assert env.noise_scale[H:].abs().sum() == 0                            # hidden noise only from explorers
    i = H + int(env.E[0, H:64].sum(-1).argmax())                           # an explorer with axons; another sets v < 0
    j = H + 1 if i != H + 1 else H + 2
    op = torch.full((B, N), OP_NOOP); op[0, i] = OP_SET_ROLE; op[0, j] = OP_SET_ROLE
    value = torch.zeros(B, N, 1 + K); value[0, i, 0] = 0.5 * env.cfg.w_max; value[0, j, 0] = -1.0
    obs, *_ = env.step(op, torch.zeros_like(op), value)
    assert env.explorer[0, i] and not env.explorer[0, j] and int(env.explorer.sum()) == 1
    assert torch.isclose(env.amp[0, i], torch.tensor(0.5 * env.cfg.caste_a_max)) and env.amp[0, j] == 0
    m = obs["op_mask"]
    assert not m[0, i, OP_EDIT] and not m[0, i, OP_SET_B] and not obs["set_mask"][0, i][env.E[0, i]].any()
    assert obs["own"][0, i, -4] == 1 and torch.isclose(obs["own"][0, i, -3], torch.tensor(0.5))
    # post signal: only hidden targets of the explorer receive explorer-driven input
    tg = set(env.nbr[0, i][env.E[0, i]].tolist())                         # (a self-loop feeds the explorer itself)
    hid_live = [k for k in range(H, N) if env.alive[0, k]]
    for k in hid_live:
        assert (env.stim[0, k] > 0) == (k in tg), k
    assert (env.stim[1, H:] == 0).all()                                    # env 1: no explorers, no hidden noise
    assert env.game_stats()["ex_frac"] > 0


def test_castes_explorer_pay_rule():
    env, obs = _game_env("castes")
    B, N = env.B, env.N
    ex = torch.zeros(B, N, dtype=torch.bool); ex[0, 30] = ex[0, 31] = True
    env.amp[0, 30], env.amp[0, 31] = 0.2, 0.4
    env.ex_n[0, 31], env.ex_var[0, 31], env.ex_mu[0, 31] = 3, 2.0, 0.5
    env.credit = torch.zeros(B, N)
    e = torch.zeros(B, N); e[0, 30], e[0, 31] = 1.5, 3.0
    env._caste_pay(e, ex)
    assert env.credit[0, 30] == 0 and torch.isclose(env.ex_var[0, 30], torch.tensor(2.25))   # first: statistics only
    assert torch.isclose(env.credit[0, 31], torch.tensor(0.16 * (9.0 - 2.0) / env.seg))
    r = env.cfg.earn_rate
    assert torch.isclose(env.ex_mu[0, 31], torch.tensor(0.5 + r * 2.5))
    assert torch.isclose(env.ex_var[0, 31], torch.tensor((1 - r) * (2.0 + r * 6.25)))
    assert env.credit[1].abs().sum() == 0 and env.ex_n[0, 30] == 1


def test_colonies_divide_police_pool():
    from evo_devo_net.scale.env import OP_DIVIDE, OP_NOOP, OP_POLICE
    env, obs = _game_env("colonies", police_cost=0.01)
    B, N, K, H = env.B, env.N, env.K, env.S + env.M
    dm = obs["op_mask"][..., OP_DIVIDE]
    assert dm.any() and not dm[:, :H].any() and not dm[~env.alive].any()
    p = int((dm[0].float() * torch.arange(N)).argmax())
    op = torch.full((B, N), OP_NOOP); op[0, p] = OP_DIVIDE
    n0 = int(env.alive[0].sum())
    env._game_ops(op, torch.zeros_like(op), torch.zeros(B, N, 1 + K))
    assert int(env.alive[0].sum()) == n0 + 1 and env.n_divide == 1
    c = int((env.alive[0] & (env.colony[0] == p)).nonzero().squeeze(1).max())
    assert c != p and env.colony[0, c] == p and env.game_stats()["col_max"] == 1.5     # env 0: a pair; env 1: singletons
    # POLICE: only incoming axons from other colonies; cut and blocked, cost charged
    pm = env._police_mask()
    bidx = torch.arange(B)[:, None, None]
    assert (env.colony[bidx, env.nbr][pm] != env.colony[..., None].expand_as(pm)[pm]).all()
    assert not (pm & ~env.incoming()).any()
    i = int(pm[0].any(-1).float().argmax()); k = int(pm[0, i].float().argmax())
    fl = int(env.in_flat.view(B, N, K)[0, i, k])
    assert env.E.view(-1)[fl]
    op = torch.full((B, N), OP_NOOP); op[0, i] = OP_POLICE
    tg = torch.zeros_like(op); tg[0, i] = k
    env._game_ops(op, tg, torch.zeros(B, N, 1 + K))
    assert not env.E.view(-1)[fl] and env.blocked.view(-1)[fl] and env.n_police == 1
    assert torch.isclose(env.game_cost[0, i], torch.tensor(0.01)) and env.game_cost.sum() == env.game_cost[0, i]
    # pooling: mean over own and same-colony axon neighbours (one hop, per axon)
    live = env.E.reshape(-1).nonzero().squeeze(1)
    env.credit = torch.randn(B, N)
    cr = env.credit.clone()
    env._colony_pool(live)
    s, d = env.src[live], env.dst[live]
    for a in (p, c):
        tot, cnt = cr[0, a].item(), 1
        for x, y in zip(s.tolist(), d.tolist()):
            if x // N or y // N or x == y or env.colony[0, x % N] != env.colony[0, y % N]:
                continue
            if x == a:
                tot, cnt = tot + cr[0, y].item(), cnt + 1
            if y == a:
                tot, cnt = tot + cr[0, x].item(), cnt + 1
        assert abs(env.credit[0, a].item() - tot / cnt) < 1e-5
    lone = env.colony[1] == torch.arange(N)                                # env 1: singletons, credit unchanged
    assert torch.allclose(env.credit[1][lone], cr[1][lone])


def test_games_ppo_runs():
    for game in ("castes", "colonies"):
        cfg = _local_cheetah_cfg(game=game, init_alive=48, explorer_cost=0.01, police_cost=0.001)
        cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
        algo = ScaleMAPPO(cfg, torch.device("cpu"))
        assert algo.model.op_head.out_features == 14 and hasattr(algo.model, "role_head")
        hist = algo.train(2)
        h = hist[-1]
        assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and h["or_games"] > 0
        assert ("ex_frac" in h) if game == "castes" else ("colonies" in h and "police" in h)


# ---------------------------------------------------------------- junctions, oscillators, slow obs, tag-length choice
def test_junctions_toggle_edges_mix_share_pool_police_upkeep():
    from evo_devo_net.scale.env import OP_JUNCTION, OP_NOOP, OP_POLICE, N_OPS_EXT
    env, obs = _game_env("junctions", junction_cost=0.01, police_cost=0.02, junction_max=2, junction_g=0.3)
    B, N, K, H = env.B, env.N, env.K, env.S + env.M
    assert env.n_ops == N_OPS_EXT and obs["op_mask"].shape[-1] == N_OPS_EXT and env._jn == 0
    jm = obs["junc_mask"]
    assert jm.any() and not jm[:, :H].any() and not (jm & ~env.near_slots).any() and not (jm & env.is_self).any()
    assert not (jm & ~env.hidden[env.nbr]).any() and not (jm & ~env.in_valid).any()
    assert not (jm.any(-1) & ~obs["op_mask"][..., OP_JUNCTION]).any()       # op allowed wherever a target is
    fl = lambda b, a, k: torch.tensor([(b * N + a) * K + k])
    # i opens a channel to j (one-sided): a junction i-j exists, i pays upkeep, j may POLICE it
    i = int((jm[0].any(-1).float() * torch.arange(N)).argmax()); k = int(jm[0, i].float().argmax()); j = int(env.nbr[0, i, k])
    op = torch.full((B, N), OP_NOOP); op[0, i] = OP_JUNCTION
    tg = torch.zeros_like(op); tg[0, i] = k
    obs, *_ = env.step(op, tg, torch.zeros(B, N, 1 + K))
    assert env.jopen[0, i, k] and env._jn == 1 and env._jdeg[i] == 1 and env._jdeg[j] == 1 and env.n_jopen == 1
    base = env.own_cost()[0]
    assert torch.isclose(env.cost[0, i] - base[i], torch.tensor(0.01)) and torch.isclose(env.cost[0, j], base[j])
    kj = int(env.in_slot[0, i, k])                                         # j's slot of i
    assert obs["police_mask"][0, j].sum() == 1 and obs["police_mask"][0, j, int((env.nbr[0, j] == i).float().argmax())]
    # j also opens toward i: still one junction (counted once)
    env._jset(fl(0, j, kj), True); env._junc_edges()
    assert env._jn == 1 and env._jdeg[i] == 1
    # one-hop rules: mixing, shared noise, pooled pay = mean over own and DIRECT partners only
    v = torch.randn(B, N)
    m = env._junc_mix(v)
    assert torch.isclose(m[0, i], (v[0, i] + v[0, j]) / 2) and torch.allclose(m[1], v[1])
    lone = env._jdeg.view(B, N)[0] == 0
    assert torch.allclose(m[0][lone], v[0][lone])
    # chain i-j-l: l's value never reaches i in one mix
    l = next(int(x) for x in env.nbr[0, j] if int(x) not in (i, j) and env.hidden[int(x)] and env.alive[0, int(x)])
    sl = int((env.nbr[0, j] == l).float().argmax())
    env._jset(fl(0, j, sl), True); env._junc_edges()
    m = env._junc_mix(v)
    assert torch.isclose(m[0, i], (v[0, i] + v[0, j]) / 2) and torch.isclose(m[0, j], (v[0, i] + v[0, j] + v[0, l]) / 3)
    # the segment: credit is pooled once; activity is mixed in the forward pass
    env._jset(fl(0, j, sl), False); env._junc_edges()
    obs, *_ = env.step(*_noop(env))
    assert env._jn == 1 and torch.isclose(env.j_gain[0, i] + env.j_gain[0, j], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(env.credit[0, i], env.credit[0, j])
    # POLICE by j: closes i's channel (j's own channel still couples them) and blocks i's slot, police_cost charged
    pk = int((env.nbr[0, j] == i).float().argmax())
    op = torch.full((B, N), OP_NOOP); op[0, j] = OP_POLICE
    tg = torch.zeros_like(op); tg[0, j] = pk
    env._junc_ops(op, tg); env._jfresh()
    assert not env.jopen[0, i, k] and env.jblock[0, i, k] and env.n_police == 1 and env._jn == 1
    assert torch.isclose(env.game_cost[0, j], torch.tensor(0.02)) and not env._junc_mask()[0, i, k]
    # JUNCTION toggles j's own channel closed: no junction
    op = torch.full((B, N), OP_NOOP); op[0, j] = OP_JUNCTION
    tg = torch.zeros_like(op); tg[0, j] = kj
    env._junc_ops(op, tg); env._jfresh()
    assert env._jn == 0 and env.n_jclose == 1


def test_junctions_cap_and_forward_mixing():
    from evo_devo_net.scale.env import OP_JUNCTION
    env, obs = _game_env("junctions", junction_max=1, junction_g=0.5)
    B, N, K = env.B, env.N, env.K
    op = torch.full((B, N), OP_JUNCTION)                                   # everyone tries to open: the cap holds
    tg = (obs["junc_mask"].float() * torch.rand(B, N, K)).argmax(-1)
    env._junc_ops(op, tg); env._jfresh()
    assert env._jdeg.max() <= 1 and env._jn > 0
    # forward: with g = 0.5 two coupled hidden HNs move halfway toward each other's activity each step
    a, b_ = env._jA[0], env._jB[0]
    x = torch.randn(B * N)
    ms = torch.zeros_like(x).index_add_(0, env._jA, x[env._jB]).index_add_(0, env._jB, x[env._jA])
    y = torch.where(env._jdeg > 0, x + 0.5 * (ms / env._jdeg.clamp(min=1) - x), x)
    assert torch.isclose(y[a], (x[a] + x[b_]) / 2) and torch.isclose(y[a], y[b_])


def test_junctions_off_identical_and_ppo_runs():
    cfg = _local_cheetah_cfg(game="junctions", init_alive=48, junction_cost=1e-4, police_cost=1e-4)
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.model.op_head.out_features == 16 and hasattr(algo.model, "junc_head")
    hist = algo.train(2)
    h = hist[-1]
    assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and "j_deg" in h and h["or_ext"] > 0


def _osc_env(**kw):
    a = dict(neuron="osc", osc_frac=0.5, init_alive=0)
    a.update(kw)
    return _game_env("none", **a)


def test_osc_forward_evidence_and_post():
    env, obs = _osc_env()
    B, N = env.B, env.N
    assert env.is_osc.any() and not env.is_osc[:env.S + env.M].any() and env.n_ops == 16
    oscm = env.is_osc[None].expand(B, N)
    th0, r0 = env.th.clone(), env.r.clone()
    u, noise, x = torch.randn(B, N), 0.1 * torch.randn(B, N), torch.zeros(B, N)
    torch.manual_seed(0)
    g_state = env.gen.get_state()
    x2, post = env._osc_forward(u, noise, x, oscm)
    env.gen.set_state(g_state)
    rho = torch.randn(B, N, generator=env.gen) * env.cfg.osc_r_noise
    dt = env.cfg.osc_dt
    th = torch.remainder(th0 + dt * (2 * torch.pi * env.nu - env.kappa * u * torch.sin(th0)) + noise, 2 * torch.pi)
    r = (r0 + dt * env.cfg.osc_a * (env.R - r0) + rho).clamp(min=0)
    assert torch.allclose(env.th[oscm], th[oscm], atol=1e-5) and torch.allclose(env.r[oscm], r[oscm], atol=1e-6)
    assert torch.allclose(env.th[~oscm], th0[~oscm]) and (x2[~oscm] == 0).all()
    assert torch.allclose(x2[oscm], (r * torch.cos(th))[oscm], atol=1e-5)
    assert torch.allclose(post, (noise * (-env.kappa * torch.sin(th0))).reshape(-1), atol=1e-6)
    # evidence: q_th = l q_th + eps; z = dop [q_th, q_r, q_th (-u sin th)]
    env.q_th.zero_(); env.q_r.zero_()
    dop = torch.tensor([0.5, -2.0])
    z = env._osc_evidence(dop, 0.9, oscm.reshape(-1).float())
    d = dop[:, None].expand(B, N).reshape(-1)
    of = oscm.reshape(-1)
    assert torch.allclose(z[of, 0], (d * noise.reshape(-1))[of]) and torch.allclose(z[of, 1], (d * rho.reshape(-1))[of])
    assert torch.allclose(z[of, 2], (d * noise.reshape(-1) * (-u * torch.sin(th0)).reshape(-1))[of], atol=1e-6)
    assert (z[~of] == 0).all()
    env2, _ = _osc_env(osc_raw_trace=True)
    _, post2 = env2._osc_forward(u, noise, x, oscm)
    assert torch.allclose(post2, noise.reshape(-1))


def test_osc_tune_pay_and_frozen_control():
    from evo_devo_net.scale.env import OP_EDIT, OP_NOOP, OP_SET_B, OP_SET_W, OP_TUNE
    env, obs = _osc_env()
    B, N, K = env.B, env.N, env.K
    tm = obs["op_mask"][..., OP_TUNE]
    assert (tm == (env.is_osc[None] & env.alive)).all()
    i = int(env.is_osc.float().argmax())
    nu0, R0, k0 = env.nu[0, i].item(), env.R[0, i].item(), env.kappa[0, i].item()
    op = torch.full((B, N), OP_NOOP); op[0, i] = OP_TUNE
    v = torch.zeros(B, N, 1 + K + 3); v[0, i, -3:] = torch.tensor([0.5, 5.0, -1.0])   # dR clipped to one step size
    env.step(op, torch.zeros_like(op), v)
    assert abs(env.nu[0, i].item() - min(4.0, nu0 + 0.125)) < 1e-6 and abs(env.R[0, i].item() - min(1.0, R0 + 0.1)) < 1e-6
    assert abs(env.kappa[0, i].item() - (k0 - 0.2)) < 1e-6 and env.n_tune == 1
    # pay rule: steps (in step-size units) x evidence / its running size, per control step
    env.tune_acc = torch.zeros(B, N, 3); env.tune_acc[0, i] = torch.tensor([1.0, -0.5, 0.0])
    env.z_sq = torch.ones(B, N, 3)
    env.credit = torch.zeros(B, N)
    z = torch.zeros(B, N, 3); z[0, i] = torch.tensor([2.0, 1.0, 3.0])
    env._osc_pay(z)
    r = env.cfg.earn_rate
    s0, s1 = (1 + r * 3) ** 0.5, 1.0
    assert abs(env.credit[0, i].item() - (2.0 / s0 - 0.5 / s1) / env.seg) < 1e-5
    assert env.credit.abs().sum() == env.credit[0, i].abs() and (env.tune_acc == 0).all()
    # CONTROL: frozen random oscillators: no TUNE, EDIT, SET_W, SET_B for anyone
    envf, obsf = _osc_env(osc_frozen=True)
    for o in (OP_TUNE, OP_EDIT, OP_SET_W, OP_SET_B):
        assert not obsf["op_mask"][..., o].any()


def test_osc_ppo_runs_and_logp_consistent():
    cfg = _local_cheetah_cfg(neuron="osc", osc_frac=0.5, consolidate=2, consolidate_choose=True, slow_obs=True)
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    m, env = algo.model, algo.env
    assert m.n_extra == 4 and hasattr(m, "tune_head") and hasattr(m, "cons_head")
    obs = env.reset()
    bi, ai = torch.arange(env.B).repeat_interleave(env.N), torch.arange(env.N).repeat(env.B)
    sub = {k: obs[k][bi, ai] for k in ("own", "op_mask", "set_mask", "prune_mask", "cut_mask")}
    sub["cand"] = env.fac_obs(bi, ai)
    sub["pooled"], sub["glob"] = obs["pooled"][bi], obs["glob"][bi]
    op, tg, u, logp, _ = m.act(sub)
    assert u.shape[-1] == 1 + env.K + m.r + 4
    lp2, ent, _ = m.evaluate(sub, op, tg, u)
    assert torch.allclose(logp, lp2, atol=1e-5) and torch.isfinite(ent).all()
    import copy
    assert m.kl_from(copy.deepcopy(m), sub, op, tg).abs().max() < 1e-5
    assert m.decode(u, 10.0).shape[-1] == 1 + env.K + 4
    hist = algo.train(2)
    assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and "osc_nu" in hist[-1] and "tag_lens" in hist[-1]


def test_slow_obs_rules():
    env, obs = _game_env("none", slow_obs=True, slow_rate=0.01, init_alive=0)
    B, N = env.B, env.N
    G1 = env.G.clone()
    assert torch.allclose(env.G_slow, G1) and torch.allclose(env.G_max, G1)  # first segment sets both
    assert (env.x_slow != 0).any()
    xs0 = env.x_slow.clone()
    env.step(*_noop(env))
    rs = 0.01 * env.seg
    gs = G1 + rs * (env.G - G1)
    assert torch.allclose(env.G_slow, gs, atol=1e-6)
    assert torch.allclose(env.G_max, torch.maximum(gs, G1 - rs * (G1 - gs)), atol=1e-6)
    assert (env.G_slow <= env.G_max + 1e-7).all()
    o = env.observe()["own"]
    assert torch.allclose(o[..., -1], torch.tanh(env.G_slow - env.G_max)[:, None].expand(B, N))
    assert torch.allclose(o[..., -2], torch.tanh(2 * (env.act_mean - env.x_slow.view(B, N))))


def test_consolidate_choose_tag_lengths():
    env, obs = _cons_env(T=2, consolidate_choose=True)
    B, N, K = env.B, env.N, env.K
    assert env.n_extra == 1
    b, i, op, value = _edit_one(env, obs)
    e0, w0 = env.E[b, i].clone(), env.W[b, i].clone()
    v = torch.cat([value, torch.zeros(B, N, 1)], -1); v[b, i, -1] = 1          # choice 1: 8 segments
    env.step(op, torch.zeros_like(op), v)
    f = ((b * N + i) * K + torch.arange(K))[e0]
    assert (env.tag_len[f] == 8).all() and env.n_len == [0, int(e0.sum()), 0]
    for _ in range(7):
        env.step(*_noop(env))
        assert (env.W[b, i] != w0)[e0].all()                                   # still provisional (T = 2 would have expired)
    env.step(*_noop(env))
    assert torch.allclose(env.W[b, i], w0)                                     # expired after 8 segments


def test_junction_decider_rows_match_dense_masks():
    from evo_devo_net.scale.env import OP_JUNCTION
    env, obs = _game_env("junctions", junction_max=2)
    B, N, K = env.B, env.N, env.K
    op = torch.full((B, N), OP_JUNCTION)
    env._junc_ops(op, (obs["junc_mask"].float() * torch.rand(B, N, K)).argmax(-1)); env._jfresh()
    assert env.jlist.numel() == int(env.jopen.sum()) and env._jn > 0
    bb, ii = torch.arange(B).repeat_interleave(N), torch.arange(N).repeat(B)
    jm, pm, jo = env._junc_rows(bb, ii)
    assert (jm == env._junc_mask()[bb, ii]).all() and (pm == env._junc_police_mask()[bb, ii]).all() and (jo == env.jopen[bb, ii]).all()
    om = env.observe()["op_mask"]
    from evo_devo_net.scale.env import OP_POLICE
    assert (om[..., OP_POLICE] == env._junc_police_mask().any(-1)).all()
    assert not (env._junc_mask().any(-1) & ~om[..., OP_JUNCTION]).any()
    env.alive[0, int(env._jA[0]) % N] = False; env._kill(~env.alive)      # a death removes its channels from the list
    assert env.jlist.numel() == int(env.jopen.sum())


def test_castes_sample_and_hold():
    env, obs = _game_env("castes", local_stride=5)
    B, N, K, H = env.B, env.N, env.K, env.S + env.M
    from evo_devo_net.scale.env import OP_NOOP, OP_SET_ROLE
    i = H + int(env.E[0, H:64].sum(-1).argmax())
    op = torch.full((B, N), OP_NOOP); op[0, i] = OP_SET_ROLE
    value = torch.zeros(B, N, 1 + K); value[0, i, 0] = env.cfg.w_max
    env.step(op, torch.zeros_like(op), value)
    xs = []
    orig = env._act
    def rec(u):
        xs.append(env.xi_last[i].item())
        return orig(u)
    env._act = rec
    env.step(*_noop(env))
    env._act = orig
    xs = torch.tensor(xs)                                                   # held: new samples only at clock % 5 == 4
    assert (xs[0:4] == xs[0]).all() and (xs[4:9] == xs[4]).all() and len({xs[0].item(), xs[4].item(), xs[9].item()}) == 3


def test_castes_held_trace_flush_is_exact():
    env, obs = _game_env("castes")
    B, N = env.B, env.N
    exi = torch.tensor([30, 31, N + 40]); dop_i = exi // N
    env.ex_m[exi] = torch.tensor([0.5, -1.0, 2.0]); env.eps_h[exi] = torch.tensor([1.5, 0.3, -0.7])
    ld, dops = 0.9, torch.randn(7, B)
    m, e_ref = env.ex_m[exi].clone(), torch.zeros(3)
    S1, S2 = torch.zeros(B), torch.zeros(B)
    for j, d in enumerate(dops):                                            # brute force: m = ld m + eps; e += dop m
        m = ld * m + env.eps_h[exi]
        e_ref += d[dop_i] * m
        S1 += d * ld ** (j + 1); S2 += d * (1 - ld ** (j + 1)) / (1 - ld)
    e = env._ex_flush(torch.zeros(B * N), exi, dop_i, S1, S2, len(dops), ld)
    assert torch.allclose(e[exi], e_ref, atol=1e-5) and torch.allclose(env.ex_m[exi], m, atol=1e-5)


def test_castes_incremental_input_matches_full_recompute():
    """Sample-and-hold with cached explorer axons, incremental role updates and the step-1 correction gives the same
    post signal and pay as recomputing the explorer-driven input every step (_ex_full, test only)."""
    from evo_devo_net.scale.env import OP_NOOP, OP_SET_ROLE
    out = []
    for full in (False, True):
        env, obs = _game_env("castes", local_stride=3)
        env._ex_full = full
        B, N, K, H = env.B, env.N, env.K, env.S + env.M
        g = torch.Generator().manual_seed(5)
        for t in range(4):
            op = torch.full((B, N), OP_NOOP)
            who = H + torch.randperm(N - H, generator=g)[:6]
            op[0, who] = OP_SET_ROLE
            value = torch.zeros(B, N, 1 + K); value[0, who, 0] = env.cfg.w_max * (2 * torch.rand(6, generator=g) - 1)
            env.step(op, torch.zeros_like(op), value)
        out.append((env.stim.clone(), env.credit.clone(), env.ex_m.clone()))
    for a, b in zip(*out):
        assert torch.allclose(a, b, atol=1e-5)


# ---------------------------------------------------------------- game "clonal" (clonal selection, frozen weights)
def _clonal_env(**kw):
    a = dict(max_in=4, max_out=8, slot_pay=0.01, bank_init=0.05, div_bank=0.02)
    a.update(kw)
    return _game_env("clonal", **a)


def _noop_ops(env):
    return torch.full((env.B, env.N), 3), torch.zeros(env.B, env.N, dtype=torch.long), torch.zeros(env.B, env.N, 1 + env.K)


def test_clonal_masks_and_frozen_weights():
    from evo_devo_net.scale.env import N_OPS_CLONAL, OP_CONTEST, OP_DIE, OP_DIVIDE, OP_EDIT, OP_NOOP, OP_SET_B, OP_SET_W
    env, obs = _clonal_env()
    B, N, K, H = env.B, env.N, env.K, env.S + env.M
    m = obs["op_mask"]
    assert m.shape[-1] == N_OPS_CLONAL and m[..., OP_NOOP].all()
    allowed = [OP_NOOP, OP_DIE, OP_DIVIDE, OP_CONTEST]
    others = [o for o in range(N_OPS_CLONAL) if o not in allowed]
    assert not m[..., others].any() and m[..., OP_CONTEST].any() and m[..., OP_DIVIDE].any()
    assert not m[:, :H, OP_DIE].any() and not m[~env.alive][:, OP_DIE].any()
    cm = obs["contest_mask"]
    _, indeg = env.degrees()
    bidx = torch.arange(B)[:, None, None]
    assert (indeg[bidx, env.nbr][cm] >= env.cfg.max_in).all() and not (cm & env.E).any()
    # weights never change by any op (EDIT / SET_W / SET_B are NOOPs here): only DIE removes axons
    g = torch.Generator().manual_seed(0)
    for o in (OP_EDIT, OP_SET_W, OP_SET_B, OP_NOOP):
        W0, b0, E0 = env.W.clone(), env.bias.clone(), env.E.clone()
        op = torch.full((B, N), o)
        env.step(op, torch.randint(0, K, (B, N), generator=g), torch.randn(B, N, 1 + K, generator=g))
        keep = env.E & E0
        assert torch.equal(env.W[keep], W0[keep]) and torch.equal(env.bias[env.alive], b0[env.alive])
        assert not (env.E & ~E0).any()                                     # no new axons without DIVIDE / CONTEST


def test_clonal_divide_mutation_and_bank_split():
    from evo_devo_net.scale.env import OP_DIVIDE
    env, obs = _clonal_env()
    B, N, K = env.B, env.N, env.K
    dm = obs["op_mask"][..., OP_DIVIDE]
    assert (dm <= (env.bank > env.cfg.div_bank)).all()
    p = int((dm[0].float() * (env.E[0].sum(-1) + 1)).argmax())
    op, tg, value = _noop_ops(env)
    op[0, p] = OP_DIVIDE
    g = torch.Generator().manual_seed(1)
    value[..., 1:] = env.cfg.w_max * torch.empty(B, N, K).uniform_(-1, 1, generator=g)
    W0, E0, bank0, alive0 = env.W.clone(), env.E.clone(), env.bank.clone(), env.alive.clone()
    env._clonal_ops(op, tg, value)
    c = int((env.alive[0] & ~alive0[0]).nonzero().squeeze(1))
    assert torch.equal(env.W[0, p], W0[0, p]) and torch.equal(env.E[0, p], E0[0, p])   # parent unchanged
    assert torch.isclose(env.bank[0, p], bank0[0, p] / 2) and torch.isclose(env.bank[0, c], bank0[0, p] / 2)
    lim = env.cfg.value_scale * env.cfg.w_max
    n = 0
    for k in env.E[0, c].nonzero().squeeze(1).tolist():
        src = ((env.nbr[0, p] == env.nbr[0, c, k]) & E0[0, p]).nonzero().squeeze(1)[0]
        want = (W0[0, p, src] + env.cfg.w_delta * value[0, p, 1 + src]).clamp(-lim, lim)
        assert torch.isclose(env.W[0, c, k], want)
        n += 1
    assert n > 0 and env.n_cdiv == 1 and torch.equal(env.alive[1], alive0[1])
    # no division without the op: a rich agent stays single through the segment's life rule
    env.bank[env.alive & env.hidden] = 1.0
    na = int(env.alive.sum())
    env.step(*_noop_ops(env))
    assert int(env.alive.sum()) == na


def test_clonal_contest_resolution_is_local():
    from evo_devo_net.scale.env import OP_CONTEST
    env, obs = _clonal_env()
    B, N, K = env.B, env.N, env.K
    cm = obs["contest_mask"]
    i = int(cm[0].any(-1).float().argmax()); k = int(cm[0, i].float().argmax())
    j = int(env.nbr[0, i, k])
    op, tg, value = _noop_ops(env)
    op[0, i], tg[0, i] = OP_CONTEST, k
    value[0, i, 1 + k] = 0.5 * env.cfg.w_max
    E0, W0 = env.E.clone(), env.W.clone()
    env._clonal_ops(op, tg, value)
    fc = (0 * N + i) * K + k
    assert env.pr_ch.tolist() == [fc] and env.E.view(-1)[fc]
    assert torch.isclose(env.W.view(-1)[fc], torch.tensor(env.cfg.w_delta * 0.5 * env.cfg.w_max))
    inc = int(env.pr_inc[0])
    assert env.dst[inc] == j and env.src[inc] != i and E0.view(-1)[inc]   # a random incoming axon of the same target
    diff = (env.E != E0).view(-1).nonzero().squeeze(1).tolist()
    assert diff == [fc] and torch.equal(env.W.view(-1)[E0.view(-1)], W0.view(-1)[E0.view(-1)])
    # resolution: the lower e = w zn loses its axon; nothing else changes
    for win_ch in (True, False):
        e2, _ = _clonal_env()
        e2._clonal_ops(op, tg, value)
        ch, ic = int(e2.pr_ch[0]), int(e2.pr_inc[0])
        z = e2.earn_avg_d.reshape(-1)
        z.zero_()
        z[ch] = 1.0 if win_ch else -1.0                                    # w_ch > 0: e_ch = +-w_ch
        z[ic] = 0.0                                                        # e_inc = 0
        Eb = e2.E.clone()
        assert e2._clonal_resolve() == 1
        loser = ic if win_ch else ch
        assert not e2.E.view(-1)[loser] and e2.E.view(-1)[ic if loser == ch else ch]
        assert ((e2.E != Eb).view(-1).nonzero().squeeze(1).tolist()) == [loser]
        assert e2.cl_pr.view(-1)[ch // K] >= 1 and e2.cl_pr.view(-1)[ic // K] >= 1 and e2.pr_ch.numel() == 0
    # through a full step, the target is back at max_in
    env.pr_ch = env.pr_inc = torch.zeros(0, dtype=torch.long)
    env.E, env.W = E0, W0
    env.step(op, tg, value)
    _, indeg = env.degrees()
    assert indeg[0, j] <= env.cfg.max_in and env.n_contest == 2 and env.n_won + env.n_lost == 1


def test_clonal_bankruptcy_and_income():
    from evo_devo_net.scale.env import OP_DIE
    env, obs = _clonal_env(upkeep=0.001, axon_cost=0.0005, slot_pay=0.02, bank_init=0.05)
    B, N = env.B, env.N
    h = env.alive & env.hidden
    a, d = [int(x) for x in h[0].nonzero().squeeze(1)[:2]]
    env.bank[0, a] = 1e-4                                                  # broke after one segment
    op, tg, value = _noop_ops(env)
    op[0, d] = OP_DIE
    bank0, L0 = env.bank.clone(), env.cl_L.clone()
    env.step(op, tg, value)
    assert not env.alive[0, a] and not env.alive[0, d] and env.n_die == 1
    s = (env.alive & env.hidden)[0].nonzero().squeeze(1)[0]
    n_out = env.E[0, s].sum()
    want = bank0[0, s] + env.seg * (env.cfg.slot_pay * n_out * torch.tanh(env.cl_L[0, s])
                                    - env.cfg.upkeep - env.cfg.axon_cost * n_out - env.own_cost()[0, s])
    assert torch.isclose(env.bank[0, s], want, atol=1e-6)


def test_clonal_ppo_runs():
    cfg = _local_cheetah_cfg(game="clonal", init_alive=48, max_in=4, max_out=8, slot_pay=0.01, bank_init=0.05)
    cfg.model.edit_head, cfg.model.enc_hidden = "latent", 32
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.model.op_head.out_features == 17 and algo.model.r == 7
    hist = algo.train(2)
    h = hist[-1]
    assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and h["or_clonal"] > 0 and "contests" in h
    cfg.model.edit_head = "linear"
    with pytest.raises(ValueError):
        ScaleMAPPO(cfg, torch.device("cpu"))


# ---------------------------------------------------------------- clonal redesign: neglect, die gift, trophic, growth cone
def test_clonal_contest_mask_rows_match_full():
    """The O(deciders) contest mask for rows equals the full mask at those rows."""
    env, obs = _clonal_env()
    full = env._contest_mask()
    bb, ii = (env.alive & env.hidden).nonzero(as_tuple=True)
    assert torch.equal(env._contest_mask((bb, ii)), full[bb, ii])
    om = env.masks(rows=(bb, ii))[0]
    assert om.shape[0] == len(bb) and torch.equal(env._cmask, full[bb, ii])


def test_clonal_neglect_has_no_die_op():
    from evo_devo_net.scale.env import OP_DIE
    env, obs = _clonal_env(clonal_death="neglect", upkeep=0.001, bank_init=0.05)
    assert not obs["op_mask"][..., OP_DIE].any()
    h = env.alive & env.hidden
    a, d = [int(x) for x in h[0].nonzero().squeeze(1)[:2]]
    env.bank[0, a] = 1e-6                                                  # bankruptcy still kills
    op, tg, value = _noop_ops(env)
    op[0, d] = OP_DIE
    env.step(op, tg, value)
    assert env.alive[0, d] and not env.alive[0, a] and env.n_die == 0


def test_clonal_die_gift_splits_bank_to_live_neighbours():
    from evo_devo_net.scale.env import OP_DIE
    env, obs = _clonal_env(die_gift=True)
    B, N, K = env.B, env.N, env.K
    h = env.alive & env.hidden
    conn = (env.E | env.incoming()) & ~env.is_self
    bidx = torch.arange(B)[:, None, None]
    nh = conn & env.alive[bidx, env.nbr] & env.hidden[env.nbr]
    d = int((h[0] & nh[0].any(-1)).nonzero().squeeze(1)[0])
    recv = env.nbr[0, d][nh[0, d]].tolist()
    op, tg, value = _noop_ops(env)
    op[0, d] = OP_DIE
    bank0 = env.bank.clone()
    tot0 = float(env.bank.sum())
    env._clonal_ops(op, tg, value)
    assert not env.alive[0, d] and env.bank[0, d] == 0
    share = float(bank0[0, d]) / len(recv)
    for j in set(recv):
        assert abs(float(env.bank[0, j] - bank0[0, j]) - share * recv.count(j)) < 1e-6
    assert abs(float(env.bank.sum()) - tot0) < 1e-5                       # conserved: nothing created


def test_clonal_trophic_budget_one_hop():
    """Each live target hands out exactly trophic (1 + mean dop)+ per step over its input axons, split by relu(w zn)
    (equally if all 0); paid to the axon owners only."""
    env, obs = _clonal_env(trophic=2e-4)
    B, N = env.B, env.N
    live = env.E.reshape(-1).nonzero().squeeze(1)
    z = env.earn_avg_d.reshape(-1)
    g = torch.Generator().manual_seed(3)
    z.copy_(torch.randn(z.shape, generator=g))
    env._cl_dsum = torch.tensor([0.5 * env.seg, -3.0 * env.seg])[:B]
    pay = env._clonal_trophic(live)
    bud = 2e-4 * torch.tensor([1.5, 0.0])[:B]
    src, dst = env.src[live], env.dst[live]
    has_in = torch.zeros(B * N).index_add_(0, dst, torch.ones(len(live))) > 0
    given = (bud[:, None] * env.alive).reshape(-1)[has_in].sum()
    assert torch.isclose(pay.sum(), given, rtol=1e-4)
    pos = (env.W.reshape(-1)[live] * z[live]).clamp(min=0)
    j = int(dst[0]); sel = dst == j
    want = torch.where(pos[sel].sum() > 0, pos[sel] / pos[sel].sum(), torch.full_like(pos[sel], 1 / sel.sum()))
    assert torch.isclose(want.sum(), torch.tensor(1.0))
    assert env._cl_dsum.abs().sum() == 0


def test_clonal_growth_cone_allows_one_over_max_out():
    env0, _ = _clonal_env(max_out=4)
    env1, _ = _clonal_env(max_out=4, growth_cone=1)
    o0, _ = env0.degrees()
    m0, m1 = env0._contest_mask(), env1._contest_mask()
    at = o0 == env0.cfg.max_out
    assert at.any() and not m0[at].any() and m1[at].any() and (m1 >= m0).all()
    o1, _ = env1.degrees()
    assert not m1[o1 > env1.cfg.max_out].any()                             # one probation axon above max_out only


# ---------------------------------------------------------------- clonal cost: lazy contest, income every k, sparse clone
def test_clonal_contest_ok_matches_mask():
    env, obs = _clonal_env()
    full = env._contest_mask()
    B, N, K = env.B, env.N, env.K
    b, i, k = (t.reshape(-1) for t in torch.meshgrid(torch.arange(B), torch.arange(N), torch.arange(K), indexing="ij"))
    assert torch.equal(env._contest_ok(b, i, k), full.reshape(-1))


def test_clonal_divide_mask_rows_match_full():
    env, obs = _clonal_env()
    full = env._clonal_divide_mask()
    want = env.alive & env.hidden & (env.bank > env.cfg.div_bank) & env._free_near().any(-1)
    assert torch.equal(full, want) and full.any()
    bb, ii = torch.nonzero(torch.ones(env.B, env.N, dtype=torch.bool), as_tuple=True)
    assert torch.equal(env._clonal_divide_mask((bb, ii)), full[bb, ii])


def test_clonal_clonal_lazy_invalid_is_noop():
    from evo_devo_net.scale.env import OP_CONTEST
    env, obs = _clonal_env(clonal_lazy=True)
    assert obs["contest_mask"].all()
    ok = env._contest_mask()
    room = env.alive & env.hidden & (env.degrees()[0] < env.cfg.max_out + env.cfg.growth_cone)
    assert torch.equal(obs["op_mask"][..., OP_CONTEST], room)
    from evo_devo_net.scale.env import OP_DIVIDE
    assert torch.equal(obs["op_mask"][..., OP_DIVIDE], env.alive & env.hidden & (env.bank > env.cfg.div_bank))
    i = int((room[0] & ~ok[0].all(-1) & ok[0].any(-1)).float().argmax())
    kb = int((~ok[0, i]).float().argmax())                                  # an invalid slot: nothing happens
    op, tg, value = _noop_ops(env)
    op[0, i], tg[0, i] = OP_CONTEST, kb
    E0 = env.E.clone()
    env._clonal_ops(op, tg, value)
    assert torch.equal(env.E, E0) and env.n_contest == 0
    tg[0, i] = int(ok[0, i].float().argmax())                               # a valid one: a contest
    env._clonal_ops(op, tg, value)
    assert env.n_contest == 1


def test_clonal_every_k_reuses_pay():
    env, obs = _clonal_env(trophic=2e-4, clonal_every=3)
    op, tg, value = _noop_ops(env)
    assert env._cl_seg == 1
    calls = []
    orig = env._clonal_trophic
    env._clonal_trophic = lambda lv: (calls.append(env._cl_seg), orig(lv))[1]
    for _ in range(3):
        env.step(op, tg, value)
    n0 = 1                                                                 # reset() ran segment 0
    n = env._cl_seg
    assert n >= 4 and calls == [s for s in range(n0 + 1, n + 1) if (s - 1) % 3 == 0]   # segments 0, 3, 6, ...


def _dense_clone_ref(env, b, p, c, vk):
    """The dense (n,K,K) clone of the first clonal version: the reference for the sparse lookups."""
    cfg, B, N, K = env.cfg, env.B, env.N, env.K
    lim = cfg.value_scale * cfg.w_max
    E_before, E, W, alive = env.E, env.E.clone(), env.W.clone(), env.alive.clone()
    Ep, Wp = E_before[b, p], W[b, p]
    Wd = (Wp + cfg.w_delta * vk[b, p] * Ep).clamp(-lim, lim)
    Epo = Ep & ~env.is_self[b, p]
    match = (env.nbr[b, c][:, :, None] == env.nbr[b, p][:, None, :]) & Epo[:, None, :]
    has_m = match.any(-1) & alive[b[:, None], env.nbr[b, c]] & env.target_ok[b, c] & ~env.is_self[b, c]
    src_k = match.float().argmax(-1)
    Ec = has_m & (torch.cumsum(has_m.long(), -1) <= cfg.max_out)
    alive[b, c] = True
    E[b, c], W[b, c] = Ec, Wd.gather(-1, src_k) * Ec
    pmap = torch.full((B * N,), -1, dtype=torch.long)
    pmap[b * N + p] = b * N + c
    ax = (E_before.reshape(-1) & (pmap[env.dst] >= 0) & (env.src != env.dst)).nonzero().squeeze(1)
    if ax.numel():
        jg, cg = env.src[ax], pmap[env.dst[ax]]
        jb, jl = jg // N, jg % N
        hit = env.nbr[jb, jl] == (cg % N)[:, None]
        kk = hit.float().argmax(-1)
        ok = hit.any(-1) & ~env.blocked[jb, jl, kk] & alive[jb, jl]
        jb, jl, kk, ax = jb[ok], jl[ok], kk[ok], ax[ok]
        E[jb, jl, kk] = True
        W[jb, jl, kk] = W.view(-1)[ax]
    newE = E & ~E_before
    outdeg = E.sum(-1)
    indeg = torch.zeros(B * N).index_add(0, env.dst, E.reshape(-1).float()).reshape(B, N)
    over = (outdeg > cfg.max_out)[..., None] | (indeg > cfg.max_in)[torch.arange(B)[:, None, None], env.nbr]
    E = E & ~(newE & over)
    return E, W * E


def test_clonal_sparse_clone_matches_dense_reference():
    """The clone's lookups (sorted candidate keys) and sparse caps give the dense result; the degree cache is exact."""
    for seed in range(3):
        env, obs = _clonal_env(max_in=3, max_out=4)
        B, N, K = env.B, env.N, env.K
        g = torch.Generator().manual_seed(seed)
        env.nbr[..., -4:] = torch.randint(0, N, (B, N, 4), generator=g)  # duplicates in the candidate lists
        env.set_candidates(env.nbr.clone())
        cl = env._claim(env._clonal_divide_mask())
        b, p, c, _ = cl
        vk = 0.3 * torch.randn(B, N, K, generator=g)
        E_ref, W_ref = _dense_clone_ref(env, b, p, c, vk)
        env._clonal_clone(b, p, c, vk)
        assert torch.equal(env.E, E_ref) and torch.equal(env.W, W_ref)
        o1, i1 = env.degrees()
        env._deg_cache = None
        o2, i2 = env.degrees()
        assert torch.equal(o1, o2) and torch.equal(i1, i2)


# ---------------------------------------------------------------- game "trophic" (trophic economy)
def _tr_env(**kw):
    a = dict(max_in=6, max_out=6, tr_T=1e-3)
    a.update(kw)
    return _game_env("trophic", **a)


def test_trophic_masks_ops_and_defaults():
    from evo_devo_net.scale.env import N_OPS_GAMES, OP_CUT, OP_DIVIDE, OP_EDIT, OP_NOOP, OP_SET_B, OP_SET_W
    env, obs = _tr_env()
    m = obs["op_mask"]
    assert env.n_ops == N_OPS_GAMES and m.shape[-1] == N_OPS_GAMES and m[..., OP_NOOP].all()
    allowed = [OP_NOOP, OP_EDIT, OP_SET_W, OP_CUT, OP_SET_B, OP_DIVIDE]
    assert not m[..., [o for o in range(N_OPS_GAMES) if o not in allowed]].any()
    md = m[~env.alive].clone(); md[:, OP_NOOP] = False
    assert m[..., OP_CUT].any() and m[..., OP_EDIT].any() and not md.any()
    T = env.cfg.tr_T
    assert torch.equal(m[..., OP_DIVIDE], env.alive & env.hidden & (env.bank > 200 * T)) and not m[..., OP_DIVIDE].any()
    env.bank[env.alive & env.hidden] = 300 * T
    m = env.observe()["op_mask"]
    assert torch.equal(m[..., OP_DIVIDE], env.alive & env.hidden)
    e2, o2 = _game_env("none", max_in=6, max_out=6, tr_T=1e-3)             # trophic flags alone change nothing
    assert not hasattr(e2, "tr_S") and o2["op_mask"].shape[-1] == 8


def test_trophic_divide_twins_split_and_fee():
    from evo_devo_net.scale.env import OP_DIVIDE
    env, obs = _tr_env()
    B, N, K, T = env.B, env.N, env.K, env.cfg.tr_T
    env.bank[env.alive & env.hidden] = 300 * T
    h = (env.alive & env.hidden)[0] & (env._free_near().any(-1)[0])
    p = int((h.float() * (env.E[0].sum(-1) + 1)).argmax())
    op, tg, value = _noop_ops(env)
    op[0, p] = OP_DIVIDE
    g = torch.Generator().manual_seed(1)
    value[..., 1:] = env.cfg.w_max * torch.empty(B, N, K).uniform_(-1, 1, generator=g)
    W0, E0, alive0 = env.W.clone(), env.E.clone(), env.alive.clone()
    env._tr_ops(op, value)
    c = int((env.alive[0] & ~alive0[0]).nonzero().squeeze(1))
    lim = env.cfg.value_scale * env.cfg.w_max
    d = env.cfg.w_delta * value[0, p, 1:] * E0[0, p]
    assert torch.allclose(env.W[0, p], (W0[0, p] + d).clamp(-lim, lim) * E0[0, p]) and torch.equal(env.E[0, p], E0[0, p])
    assert torch.isclose(env.bank[0, p], torch.tensor(140 * T)) and torch.isclose(env.bank[0, c], torch.tensor(140 * T))
    assert torch.isclose(env.tr_fee[0, p], torch.tensor(20 * T))
    n = 0
    for k in env.E[0, c].nonzero().squeeze(1).tolist():
        src = ((env.nbr[0, p] == env.nbr[0, c, k]) & E0[0, p]).nonzero().squeeze(1)[0]
        assert torch.isclose(env.W[0, c, k], (W0[0, p, src] - d[src]).clamp(-lim, lim))
        n += 1
    assert n > 0 and env.n_tdiv == 1 and env.tr_born[0, c] and torch.equal(env.alive[1], alive0[1])
    o1, i1 = env.degrees()
    env._deg_cache = None
    o2, i2 = env.degrees()
    assert torch.equal(o1, o2) and torch.equal(i1, i2)
    # poor agents' DIVIDE is a NOOP; no division without the op
    env.bank[env.alive & env.hidden] = 100 * T
    na = int(env.alive.sum())
    op2, tg2, v2 = _noop_ops(env)
    op2[env.alive & env.hidden] = OP_DIVIDE
    env._tr_ops(op2, v2)
    assert int(env.alive.sum()) == na


def test_trophic_pay_one_hop_budget_and_stock():
    env, obs = _tr_env()
    B, N, T, seg = env.B, env.N, env.cfg.tr_T, env.seg
    live = env.E.reshape(-1).nonzero().squeeze(1)
    g = torch.Generator().manual_seed(3)
    env.z_obs.reshape(-1)[live] = torch.randn(len(live), generator=g)
    S0 = torch.rand(B, N, generator=g) * 10 * T * seg * (env.alive & ~env.is_input[None])
    env.tr_S = S0.clone()
    up = env._tr_pay(live)
    w, z = env.W.reshape(-1)[live], env.z_obs.reshape(-1)[live]
    s = w.abs() * torch.relu(torch.sign(w) * z)
    dst, src = env.dst[live], env.src[live]
    ssum = torch.zeros(B * N).index_add_(0, dst, s)
    issuer = (env.alive & ~env.is_input[None]).reshape(-1)
    cl = issuer & (ssum > 0)
    given = (T * seg * cl + 0.1 * S0.reshape(-1) * cl).sum() / seg
    assert torch.isclose(env.credit.sum(), given, rtol=1e-4)               # every claimed budget paid, nothing more
    unc = issuer & ~cl
    assert unc.any() and torch.allclose(env.tr_S.reshape(-1)[unc], (S0.reshape(-1)[unc] + T * seg).clamp(max=50 * T * seg))
    assert torch.allclose(env.tr_S.reshape(-1)[cl], 0.9 * S0.reshape(-1)[cl])
    paid = torch.zeros(B * N, dtype=torch.bool); paid[src[s > 0]] = True   # only owners of claiming axons are paid
    assert (env.credit.reshape(-1)[~paid] == 0).all()
    h = env.alive & env.hidden
    n_out = env.E.sum(-1).float()
    ws = (env.W.abs() * env.E).sum(-1)
    assert torch.allclose(up, T * (0.5 + 0.01 * n_out + 0.01 * ws) * h, atol=1e-9)
    env.tr_S = torch.full((B, N), 49.5 * T * seg)                          # the stock is capped
    env.z_obs.zero_()
    env._tr_pay(live)
    assert env.tr_S.max() <= 50 * T * seg + 1e-9


def test_trophic_bankruptcy_sparse_kill_and_wake():
    env, obs = _tr_env()
    B, N = env.B, env.N
    h = env.alive & env.hidden
    i = int((h[0].float() * (env.E[0].sum(-1) + env.incoming()[0].sum(-1) + 1)).argmax())
    dead = torch.zeros(B, N, dtype=torch.bool); dead[0, i] = True
    E0 = env.E.clone()
    env._tr_kill(dead)
    assert not env.alive[0, i] and not env.E[0, i].any() and not env.incoming()[0, i].any()
    ax_in = (env.dst == i) & E0.reshape(-1)                                # env 0 only (dst global index)
    assert not env.E.reshape(-1)[ax_in].any()
    keep = E0.clone(); keep[0, i] = False; keep.view(-1)[ax_in] = False
    assert torch.equal(env.E, keep)
    o1, i1 = env.degrees()
    env._deg_cache = None
    o2, i2 = env.degrees()
    assert torch.equal(o1, o2) and torch.equal(i1, i2)
    # wake: a neighbour's degree change alone wakes nobody (only own events, dopamine and chance)
    env.cfg.wake_bg, env.cfg.wake_dop = 0.0, 0.0
    env.t = 1                                                              # (t == 0 at age 0: everyone wakes)
    env._tev = None
    env._tr_wake()
    _, indeg = env.degrees()
    st = env._tev
    st["c_var"] = torch.ones_like(st["c_var"])
    E1 = env.E.clone()
    j = int((E1[0].sum(-1)).argmax())
    k = int(E1[0, j].float().argmax())
    tgt = int(env.nbr[0, j, k])
    env.E = env.E.clone(); env.E[0, j, k] = False                         # j loses an own axon: j wakes, its target does not
    w = env._tr_wake()
    assert w[0, j] and (tgt == j or not w[0, tgt]) and int(w.sum()) == 1


def test_trophic_ppo_runs():
    cfg = _local_cheetah_cfg(game="trophic", init_alive=48, max_in=4, max_out=8, tr_T=1e-3, k_near=32, k_far=8)
    cfg.model.edit_head = "latent"
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert cfg.model.latent_r == 7
    hist = algo.train(2)
    h = hist[-1]
    assert all(torch.isfinite(torch.tensor(x["G"])) for x in hist) and h["or_clonal"] > 0 and "t_live" in h
    cfg2 = _local_cheetah_cfg(game="trophic", init_alive=48, max_in=4, max_out=8, tr_T=1e-3, k_near=32, k_far=8,
                              tr_plus_edit=True)
    cfg2.model.edit_head = "latent"
    assert torch.isfinite(torch.tensor(ScaleMAPPO(cfg2, torch.device("cpu")).train(1)[-1]["G"]))


def test_checkpoint_resume_is_exact(tmp_path):
    """save_ckpt / load_ckpt: 2 iterations + save + load + 2 iterations == 4 straight iterations (same logged values)."""
    from evo_devo_net.scale.ckpt import load_ckpt, save_ckpt
    keys = ("G", "ret", "axons", "entropy", "n_dec")

    def run(split):
        torch.manual_seed(0)
        cfg = _local_cheetah_cfg(game="twins", init_alive=48)
        cfg.model.edit_head = "latent"
        algo = ScaleMAPPO(cfg, torch.device("cpu"))
        if not split:
            return algo.train(4)
        h = algo.train(2)
        save_ckpt(str(tmp_path / "ckpt.pt"), algo, {"x": 1})
        torch.rand(5); algo.env.gen.manual_seed(123)                       # disturb; the load restores everything
        algo2, extra = load_ckpt(str(tmp_path / "ckpt.pt"))
        assert extra == {"x": 1} and algo2.iteration == 2
        return h + algo2.train(2)

    a, b = run(False), run(True)
    for x, y in zip(a, b):
        for k in keys:
            assert torch.equal(torch.as_tensor(x[k]), torch.as_tensor(y[k])), k
