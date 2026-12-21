"""Economy E1 (game e1, econ.py): rules, exactness of the cheap bookkeeping, and a short training run."""
import torch

from evo_devo_net.scale import ScaleConfig
from evo_devo_net.scale.econ import OP_DIVIDE, OP_EDIT, OP_NOOP, OP_REWIRE, E1Trainer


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
    share = e.claim[rows] / (e.cfg.e1_s0 + e.csum[tc])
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
    fee_c = e.seg * e.f * (1 + e.cfg.e1_cw * e.wabs[c])
    fee_p = e.seg * e.f * (1 + e.cfg.e1_cw * e.wabs[p])
    want = (0 - fee_p) / e.f + 0.5 * (30.0 - fee_c) / e.f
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
