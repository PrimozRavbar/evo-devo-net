"""Economy E1 (game e1, econ.py): rules, exactness of the cheap bookkeeping, and a short training run."""
import torch

from evo_devo_net.scale import ScaleConfig
import math

from evo_devo_net.scale.econ import OP_DIVIDE, OP_EDIT, OP_NOOP, OP_REWIRE, ZA, E1Trainer, m_eff, slog


def _cfg(**kw):
    cfg = ScaleConfig()
    e = cfg.env
    e.world, e.n_sensors, e.grad_features, e.learn_steps = "cheetah", 17, False, 0
    e.n_agents, e.init_alive, e.seg_steps, e.growth_steps = 400, 200, 10, 4
    e.game, e.e1_K, e.e1_W, e.e1_D, e.e1_M, e.e1_S, e.e1_init_active = "e1", 16, 20, 40, 4, 2, 8
    e.w_delta, e.init_w, e.hidden_noise, e.trace_decay = 0.01, 0.05, 0.1, 0.9
    cfg.ppo.n_envs, cfg.ppo.ppo_sample, cfg.ppo.epochs = 2, 64, 1
    for k, v in kw.items():
        setattr(e, k, v)
    return cfg


def _trainer(**kw):
    return E1Trainer(_cfg(**kw), torch.device("cpu"))


def test_e1_active_list_matches_weights_and_training_runs():
    tr = _trainer()
    for _ in range(3):
        rec = tr.train_iter()
    e = tr.env
    e.run_segment()                                                        # refresh the incremental list
    got = set(zip((e.al_place).tolist(), e.al_k.tolist()))
    rows = e.alive.nonzero().squeeze(1)
    r, k = (e.w[rows] != 0).nonzero(as_tuple=True)
    want = set(zip(rows[r].tolist(), k.tolist()))
    assert got == want
    assert rec["or_total"] > 0 and rec["fl_fwd"] > rec["fl_fwd_active"] > 0
    assert all(torch.isfinite(torch.tensor(v)) for v in (rec["ret"], rec["or_total"], rec["v_loss"]))


def test_e1_settlement_budget_fixed_unclaimed_vanishes():
    """Every live target pays at most T W per settlement window over its inputs (motors 8T); nothing from its bank."""
    tr = _trainer()
    e = tr.env
    e.run_segment()
    e.bank[:] = 12345.0                                                    # banks of targets play no role
    e.settle()
    due = e.due_mask
    rows = due.nonzero().squeeze(1)
    v = e._valid(rows)[0] & (e.w[rows] != 0)
    tc = e.tgt[rows].clamp(min=0)
    bud = torch.where(e.is_m[tc], 8 * e.T, e.T) * (e.Wg * e.seg)
    den = e.s0_of(tc) + e.csum[tc]
    share = torch.where(den > 0, e.claim[rows] / den.clamp(min=1e-12), torch.zeros_like(den))
    assert torch.allclose(e.income[rows], (bud * share * v).sum(-1), rtol=1e-5, atol=1e-6)
    per_t = torch.zeros(e.BN).index_add_(0, tc[v], share[v])               # shares of any one target sum to < 1
    assert per_t.max() < 1.0
    # csum equals the sum of posted claims (claims of live senders to live, same-generation targets)
    live = e.alive.nonzero().squeeze(1)
    vv = e._valid(live)[0]
    cs = torch.zeros(e.BN).index_add_(0, e.tgt[live].clamp(min=0)[vv], e.claim[live][vv])
    assert torch.allclose(cs[e.alive], e.csum[e.alive], atol=1e-5)


def test_e1_fees_exact_and_death_only_at_own_settlement():
    tr = _trainer()
    e = tr.env
    e.run_segment()
    rows = e.rows
    h = e.alive & e.is_h
    for r in rows[h[rows]][:5].tolist():                                   # sum |w| bookkeeping is exact
        assert torch.equal(e.wabs[r], e.w[r].abs().sum())
    e.settle()
    e.income.zero_()
    e.bank[h] = -1.0
    due = e.due_mask.clone()
    e.fees_death_reward()
    assert not (e.alive & due & e.is_h).any()                              # broke and settling: dead
    assert (e.alive & ~due & h).sum() > 0                                  # broke, not settling yet: alive


def test_e1_divide_twins_and_kin():
    tr = _trainer()
    e = tr.env
    e.run_segment()
    h = (e.alive & e.is_h).nonzero().squeeze(1)
    h = h[h % e.N >= 180]                                                  # near the live/dormant border: free places in reach
    p = h[e.nact[h].argmax()].view(1)
    e.bank[p] = 1000.0
    ob = e.observe(p)
    z = torch.tensor([[0.5, -0.3, 0.2, 0.1]])
    w0, v = e.w[p].clone(), ob["v"]
    alive0 = e.alive.clone()
    e.apply(p, ob, torch.tensor([OP_DIVIDE]), torch.zeros(1, dtype=torch.long), z, torch.zeros(1), torch.zeros(1))
    c = (e.alive & ~alive0).nonzero().squeeze(1)
    assert c.numel() == 1
    d = e._edit_vals(p, z, ob["share"], v)                                 # (recomputed after: parent row changed)
    assert torch.allclose(e.w[p] + e.w[c], 2 * w0 * v, atol=1e-6)          # twins: w + delta, w - delta
    assert torch.isclose(e.bank[p], torch.tensor(490.0)) and torch.isclose(e.bank[c], torch.tensor(490.0))
    assert int(e.parent[c]) == int(p) and e.nchild[p] == 1
    # kin: the parent's reward gets 0.5 x the child's net income (no money moves)
    e.run_segment()
    e.settle()
    e.income.zero_(); e.income[c] = 30.0
    bank_p = e.bank[p].clone()
    racc0 = e.racc.clone()
    e.fees_death_reward()
    fee_c = e.seg * e.f * (1 + e.cw * e.wabs[c])
    fee_p = e.seg * e.f * (1 + e.cw * e.wabs[p])
    assert e.kin_r == 1.0
    want = ((0 - fee_p - 20 * e.f) / e.f + 1.0 * (30.0 - fee_c) / e.f) / e.seg   # DIVIDE fee in net; per control step
    assert torch.allclose(e.racc[p] - racc0[p] * 1.0, want * e.dacc[p] / tr.cfg.ppo.gamma, atol=1e-4)
    assert torch.isclose(e.bank[p], bank_p - fee_p)


def test_e1_wakes_only_own_timer_and_bank():
    tr = _trainer()
    e = tr.env
    e.t_next[:] = 10 ** 9
    e.wake_bank[:] = False
    assert e.wakers().numel() == 0
    i = int(e.rows[30])
    e.t_next[i] = e.step_i
    assert e.wakers().tolist() == [i]


def test_e1_rewire_moves_claim_and_dead_target_slots_null():
    tr = _trainer()
    e = tr.env
    e.run_segment()
    e.settle()
    h = (e.alive & e.is_h).nonzero().squeeze(1)
    i = h[0].view(1)
    ob = e.observe(i)
    ci = ob["cmask"][0].float().argmax().view(1)
    k, j = int(ob["ks"][0, ci]), int(ob["ct"][0, ci])
    e.apply(i, ob, torch.tensor([OP_REWIRE]), ci, torch.zeros(1, 4), torch.ones(1), torch.zeros(1))
    assert int(e.tgt[i, k]) == j and e.claim[i, k] == 0
    # a target dies: slots pointing at it are nulled at the owner's next settlement / decision
    live = e.alive.nonzero().squeeze(1)
    t = e.tgt[live]
    hit = (t == j).any(-1)
    owners = live[hit]
    e._kill(torch.tensor([j]))
    e.observe(owners)
    assert not (e.tgt[owners] == j).any() and not e.alive[j]


# ---------------------------------------------------------------- round 2 (v2 design, B1-B3 fixes)
def test_e1_v2_constants_from_formulas():
    """D1 gain-1 init +-w0, D2 s0 = chance claim sum, D3 break-even T/2 = f (1 + c_w A w0)."""
    tr = _trainer()
    e = tr.env
    A = e.cfg.e1_init_active
    assert math.isclose(e.w0, 1 / math.sqrt(A))
    nz = e.w[e.w != 0].abs()
    assert torch.allclose(nz, torch.full_like(nz, e.w0))
    phi0 = math.sqrt(ZA / (2 - ZA)) / math.sqrt(2 * math.pi)
    assert math.isclose(e.s0, A * e.w0 * phi0)
    assert math.isclose(e.T / 2, e.f * (1 + e.cw * A * e.w0))


def test_e1_sigma_null_is_the_chance_scale():
    """z = sum_m P_m Q_m of independent AR(1) rings: var = sigma_P^2 sigma_Q^2 M_eff, so |z| / sigma_null > 2 at ~5%."""
    g = torch.Generator().manual_seed(0)
    M, n, rp, rq = 16, 200000, 0.8, 0.5
    def ar(r):
        x = torch.zeros(n, M)
        x[:, 0] = torch.randn(n, generator=g)
        for m in range(1, M):
            x[:, m] = r * x[:, m - 1] + math.sqrt(1 - r * r) * torch.randn(n, generator=g)
        return x
    z = (ar(rp) * ar(rq)).sum(-1)
    sn = math.sqrt(m_eff(M, rp * rq))
    assert abs(z.var().item() / sn ** 2 - 1) < 0.05
    frac = ((z / sn).abs() > 2).float().mean().item()
    assert 0.035 < frac < 0.075
    assert m_eff(M, 0.0) == M
    tr = _trainer()
    for _ in range(2):
        rec = tr.train_iter()
    assert rec["sigma_null"] > 0 and math.isfinite(rec["sigma_null"]) and 0 <= rec["zfrac2"] <= 1


def test_e1_motors_never_decide_sensors_trade_and_never_die():
    tr = _trainer()
    e = tr.env
    e.t_next[:] = 0
    w = e.wakers()
    assert not e.is_m[w].any() and e.is_s[w].any()
    e.run_segment()
    b0 = e.bank.clone()
    e.settle()
    s = e.due_mask & e.is_s & (e.income > 0)
    assert s.any() and torch.allclose(e.bank[s], b0[s] + e.income[s])      # sensors bank their income
    e.bank[e.is_s] = -1e6
    e.due_mask[e.is_s] = True
    e.fees_death_reward()
    assert e.alive[e.is_s & (torch.arange(e.BN) % e.N < e.n0)].all()       # broke sensors stay (input ports)
    assert (e.bank[e.is_m] == 0).all()                                     # motors: no fee, no bank


def test_e1_divide_mask_needs_a_free_near_place():
    tr = _trainer()
    e = tr.env
    e.run_segment()
    h = (e.alive & e.is_h).nonzero().squeeze(1)
    inner = h[(h % e.N >= 100) & (h % e.N < 120)][:4]                      # rows 5: every place within R=4 is alive
    border = h[h % e.N >= 190][:4]
    e.bank[inner], e.bank[border] = 1000.0, 1000.0
    ob = e.observe(torch.cat([inner, border]))
    assert not ob["mask"][:4, OP_DIVIDE].any() and (ob["div_c"][:4] == -1).all()
    m = ob["mask"][4:, OP_DIVIDE]
    assert m.any()
    c = ob["div_c"][4:][m]
    assert (~e.alive[c]).all() and e.is_h[c].all()


def test_e1_obs_signed_log_and_no_global_in_actor():
    assert torch.allclose(slog(torch.tensor([0.0, 1e4, -1e4])), torch.tensor([0.0, 1.0, -1.0]))
    tr = _trainer()
    e = tr.env
    e.run_segment()
    rows = (e.alive & e.is_h).nonzero().squeeze(1)[:2]
    e.bank[rows[0]], e.bank[rows[1]] = 1e3 * e.f, 1e4 * e.f
    e.live_frac = 0.1
    o1 = e.observe(rows)
    assert o1["own"][1, 3] - o1["own"][0, 3] > 0.2                         # bank not saturated
    e.live_frac = 0.9
    o2 = e.observe(rows)
    assert torch.equal(o1["own"], o2["own"]) and not torch.equal(o1["glob"], o2["glob"])


def test_e1_critic_separate_trunk_and_normalized_targets():
    tr = _trainer()
    m = tr.model
    ob = {"own": torch.randn(5, 24), "glob": torch.randn(5, 4), "mask": torch.ones(5, 5, dtype=torch.bool),
          "cand": torch.randn(5, 8, 6), "cmask": torch.ones(5, 8, dtype=torch.bool)}
    vn = m.dists(ob)[4]
    vn.sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in m.trunk.parameters())
    assert any(p.grad is not None and p.grad.any() for p in m.critic.parameters())
    ret = 1e4 + 3e3 * torch.randn(1000)
    tr.update_ret_stats(ret)
    tn = (ret - tr.ret_mu) / math.sqrt(tr.ret_var)
    assert abs(tn.mean().item()) < 1e-3 and abs(tn.std().item() - 1) < 1e-2


def test_e1_active_only_settlement_matches_full_scan():
    tr = _trainer()
    for _ in range(2):
        tr.train_iter()
    e = tr.env
    e.run_segment()
    zm0, n0 = e.zm.clone(), e.znum.clone()
    due = e.rows[((e.rows % e.N) % e.Wg == e.step_i % e.Wg) & ~e.is_m[e.rows]]
    v, t, tc = e._valid(due)
    act = v & (e.w[due] != 0)
    z = (e.P[due][:, None, :] * e.Q[tc]).sum(-1) / e.sigma_null()          # full (due x K) scan reference
    want = (zm0[due] + ZA * (z - zm0[due])) / (1 - (1 - ZA) ** (n0[due].float() + 1))
    e.settle()
    assert torch.allclose(e.zhat[due][act], want[act], atol=1e-5)
    live = e.alive.nonzero().squeeze(1)
    vv = e._valid(live)[0]
    cs = torch.zeros(e.BN).index_add_(0, e.tgt[live].clamp(min=0)[vv], e.claim[live][vv])
    assert torch.allclose(cs[e.alive], e.csum[e.alive], atol=1e-4)


def test_e1_v1_path_runs():
    tr = _trainer(e1_v2=False, e1_init_active=8)
    rec = tr.train_iter()
    assert tr.env.kin_r == 0.5 and math.isclose(tr.env.w0, 0.05) and math.isfinite(rec["v_loss"])


def test_e1_checkpoint_resume_is_exact(tmp_path):
    import random
    import numpy as np
    from evo_devo_net.scale.ckpt import load_ckpt, save_ckpt
    random.seed(0); np.random.seed(0)
    tr = _trainer()
    tr.train_iter()
    path = str(tmp_path / "ck.pt")
    save_ckpt(path, tr, {})
    a = [tr.train_iter() for _ in range(2)]
    tr2, _ = load_ckpt(path)
    b = [tr2.train_iter() for _ in range(2)]
    for x, y in zip(a, b):
        for k in ("ret", "live", "bank", "pi_loss", "v_loss", "or_total", "births", "deaths"):
            assert x[k] == y[k], k


# ---------------------------------------------------------------- round 2b
def test_e1_2b_bias_corrected_zhat_and_bank0():
    tr = _trainer()
    e = tr.env
    A = e.cfg.e1_init_active
    assert math.isclose(e.bank0, e.f * (1 + e.cw * A * e.w0) * e.Wg * e.seg * 2)
    h = e.alive & e.is_h
    assert torch.allclose(e.bank[h], torch.full_like(e.bank[h], e.bank0))
    e.run_segment()
    e.n_samp_clock = e.n_samp_clock                                        # (ring filled by the segment)
    due = e.rows[((e.rows % e.N) % e.Wg == e.step_i % e.Wg) & ~e.is_m[e.rows]]
    v, t, tc = e._valid(due)
    act = v & (e.w[due] != 0)
    z = (e.P[due][:, None, :] * e.Q[tc]).sum(-1) / e.sigma_null()
    e.settle()
    assert torch.allclose(e.zhat[due][act], z[act], atol=1e-4)            # first settlement: zhat = z (no shrink to 0)
    assert (e.znum[due][act] == 1).all()


def test_e1_2b_fanin_count_exact_and_s0_per_target():
    tr = _trainer()
    for _ in range(3):
        tr.train_iter()
    e = tr.env
    live = e.alive.nonzero().squeeze(1)
    vv = e._valid(live)[0] & e.posted[live]
    cnt = torch.zeros(e.BN).index_add_(0, e.tgt[live].clamp(min=0)[vv], torch.ones(int(vv.sum())))
    assert torch.equal(cnt[e.alive], e.pcnt[e.alive])                      # posted slots on each live target, exactly
    j = torch.tensor([int(live[e.pcnt[live].argmax()])])
    assert torch.isclose(e.s0_of(j), e.pcnt[j] * e.w0 * e.phi0).all()
