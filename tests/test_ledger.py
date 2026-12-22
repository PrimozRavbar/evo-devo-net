"""Game "ledger" (ledger lineages, ledger.py): trial restore, KEEP sign, ledger writes, event-rate cap."""
import torch

from evo_devo_net.scale import ScaleEnvConfig, ScaleMAPPO
from evo_devo_net.scale.env import (OP_DIVIDE, OP_EXTEND, OP_KEEP_M, OP_KEEP_P, OP_NOOP, OP_REVERT, OP_TRIAL, OP_TRIAL_G,
                                    N_OPS_LEDGER)


def _led_env(**kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    a = dict(n_agents=96, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False, growth_steps=8,
             seg_steps=10, init_out=8, no_direct=True, edit_all=True, w_delta=0.05, hidden_noise=0.1, local_stride=1,
             k_near=32, k_far=8, game="ledger", init_alive=64, continuous=True, persist_episodes=100, local_post="noise",
             dop_baseline="lms", max_in=6, max_out=6, tr_T=1e-3, led_tmax=3, wake_bg=0.05)
    a.update(kw)
    env = CheetahEnv(ScaleEnvConfig(**a), 2, torch.device("cpu"), seed=0)
    env.led_pmacs = 1.0                                                    # (cap large here; set by ScaleMAPPO in runs)
    obs = env.reset(layout_seed=0)
    return env, obs


def _noop(env):
    B, N, K = env.B, env.N, env.K
    return (torch.full((B, N), OP_NOOP, dtype=torch.long), torch.zeros(B, N, dtype=torch.long), torch.zeros(B, N, 1 + K))


def _pick(env):
    """A live hidden HN with an own axon, and its first axon slot."""
    h = (env.alive & env.hidden)[0] & env.E[0].any(-1)
    i = int(h.float().argmax())
    k = int(env.E[0, i].float().argmax())
    return i, k


def test_masks_only_ledger_ops():
    env, obs = _led_env()
    m = obs["op_mask"]
    assert env.n_ops == N_OPS_LEDGER and m.shape[-1] == N_OPS_LEDGER
    allowed = [OP_NOOP, OP_TRIAL, OP_TRIAL_G, OP_KEEP_P, OP_KEEP_M, OP_REVERT, OP_EXTEND, OP_DIVIDE]
    assert not m[..., [o for o in range(N_OPS_LEDGER) if o not in allowed]].any()
    assert m[..., OP_TRIAL_G].any() and not m[..., OP_KEEP_P].any()       # no trial yet: no KEEP / REVERT / EXTEND
    assert not m[:, :17, OP_TRIAL_G].any()                                 # sensors never act


def test_trial_restore_exact_revert_and_timeout():
    env, _ = _led_env()
    i, k = _pick(env)
    W0, g0 = env.W.clone(), env.gain.clone()
    op, tg, v = _noop(env)
    op[0, i], tg[0, i], v[0, i, 0] = OP_TRIAL, k, 0.3 * env.cfg.w_max
    env.step(op, tg, v)
    amp = env.cfg.led_amp * (1 + 0.3) / 2
    assert env.tr_on[0, i] and abs(float(env.tr_amp[0, i]) - amp) < 1e-6
    assert torch.isclose(env.W[0, i, k], W0[0, i, k] + env.tr_sig[0, i] * amp)
    s1 = float(env.tr_sig[0, i])
    op, tg, v = _noop(env)
    env.step(op, tg, v)
    assert float(env.tr_sig[0, i]) == -s1                                  # antithetic pair
    op[0, i] = OP_REVERT
    env.step(op, tg, v)
    assert not env.tr_on[0, i] and torch.equal(env.W, W0)                  # exact, every weight
    # timeout: NOOP until led_tmax segments, then restored; never commits
    op, tg, v = _noop(env)
    op[0, i], tg[0, i] = OP_TRIAL, k
    env.step(op, tg, v)
    op, tg, v = _noop(env)
    for _ in range(env.cfg.led_tmax):
        assert env.tr_on[0, i]
        env.step(op, tg, v)
    assert not env.tr_on[0, i] and torch.equal(env.W, W0) and env.led_cnt["timeout"] >= 1
    # gain trial: restored exactly
    op, tg, v = _noop(env)
    op[0, i] = OP_TRIAL_G
    env.step(op, tg, v)
    assert env.tr_on[0, i] and env.tr_k[0, i] == -1 and float(env.gain[0, i]) != 1.0
    op, tg, v = _noop(env)
    op[0, i] = OP_REVERT
    env.step(op, tg, v)
    assert torch.equal(env.gain, g0) and torch.equal(env.W, W0)


def test_keep_sign_from_action_only():
    for o, s in ((OP_KEEP_P, 1.0), (OP_KEEP_M, -1.0)):
        for led in (-50.0, 50.0):
            env, _ = _led_env()
            i, k = _pick(env)
            W0 = env.W.clone()
            op, tg, v = _noop(env)
            op[0, i], tg[0, i] = OP_TRIAL, k
            env.step(op, tg, v)
            amp = float(env.tr_amp[0, i])
            env.led_W[0, i] = led                                          # the ledger has no say in the commit
            op, tg, v = _noop(env)
            op[0, i] = o
            env.step(op, tg, v)
            exp = W0.clone()
            exp[0, i, k] = W0[0, i, k] + s * amp
            assert not env.tr_on[0, i] and torch.equal(env.W, exp)


def test_ledger_written_only_by_update_and_split():
    env, _ = _led_env()
    i, k = _pick(env)
    L0 = env.led_W.clone()
    op, tg, v = _noop(env)
    op[0, i], tg[0, i] = OP_TRIAL, k
    env._rows_op(env._led_ops, op, tg, v)                                  # ops alone: ledger unchanged
    assert torch.equal(env.led_W, L0)
    for o in (OP_EXTEND, OP_KEEP_P):
        op2 = torch.full_like(op, OP_NOOP)
        op2[0, i] = o
        env._rows_op(env._led_ops, op2, tg, v)
        assert torch.equal(env.led_W, L0)
    op[0, i], tg[0, i] = OP_TRIAL, k
    env._rows_op(env._led_ops, op, tg, v)
    D = torch.tensor([2.5, -1.0])
    sig, n0 = env.tr_sig.clone(), env.led_n.clone()
    env._led_post(D)                                                       # the update: a D sigma, active trials only
    on = env.tr_on & env.alive
    exp = L0 + env.cfg.led_a * D[:, None] * sig * on
    assert torch.allclose(env.led_W, exp) and torch.equal(env.led_n, n0 + on.float())
    assert float(env.led_W[0, i]) != 0.0 and (env.led_W[~on] == 0).all()
    # NOOP segments with no trial: no change
    op, tg, v = _noop(env)
    op[0, i] = OP_REVERT
    env.step(op, tg, v)
    L1 = env.led_W.clone()
    op, tg, v = _noop(env)
    env.step(op, tg, v)
    env.step(op, tg, v)
    assert torch.equal(env.led_W, L1)
    # division split: W_led / 2, n / 2 to parent and child; sum kept
    T = env.cfg.tr_T
    env.bank[env.alive & env.hidden] = 300 * T
    f = env._free_near().any(-1)[0]
    p = int(((env.alive & env.hidden)[0] & f & env.E[0].any(-1)).float().argmax())
    env.led_W[0, p], env.led_n[0, p] = 7.0, 12.0
    alive0 = env.alive.clone()
    op, tg, v = _noop(env)
    op[0, p] = OP_DIVIDE
    env._rows_op(env._led_ops, op, tg, v)
    c = int((env.alive[0] & ~alive0[0]).nonzero().squeeze(1))
    assert float(env.led_W[0, p]) == 3.5 and float(env.led_W[0, c]) == 3.5
    assert float(env.led_n[0, p]) == 6.0 and float(env.led_n[0, c]) == 6.0
    assert abs(float(env.bank[0, p]) - 150 * T) < 1e-7 and abs(float(env.bank[0, c]) - 150 * T) < 1e-7


def test_event_rate_cap_enforced():
    env, _ = _led_env(wake_bg=1.0)
    A = float(env.degrees()[0].sum())
    env.led_pmacs = env.cfg.led_cap * A * env.seg / 5.0                    # cap = 5 deciders per step
    assert env._led_cap() == 5
    env.t = 1
    w = env._led_wake()
    assert int(w.sum()) == 5 and env.led_cnt["cap_drop"] > 0
    obs = env.observe()
    assert int(obs["awake"].sum()) <= 5
    n = int(obs["awake"].sum())
    assert n * env.led_pmacs / env.seg <= env.cfg.led_cap * A + 1e-6


def test_bankruptcy_kills_hidden_only():
    env, _ = _led_env()
    i, _ = _pick(env)
    env.bank[0, i] = 1e-9
    env.bank[0, 17] = -1.0                                                 # a motor: no death
    op, tg, v = _noop(env)
    env.step(op, tg, v)
    assert not env.alive[0, i] and env.alive[0, 17] and env.led_cnt["death"] >= 1


def test_ledger_ppo_runs_and_logs_cost():
    from tests.test_scale import _local_cheetah_cfg
    cfg = _local_cheetah_cfg(game="ledger", init_alive=48, max_in=4, max_out=8, k_near=32, k_far=8, dop_baseline="lms",
                             led_cap=1e4, wake_bg=0.3)
    cfg.model.edit_head = "latent"
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.env.led_pmacs > 0
    h = algo.train(2)[-1]
    assert torch.isfinite(torch.tensor(h["G"])) and h["or_ledger"] > 0 and h["or_learn_all"] > 0 and "l_ops" in h
