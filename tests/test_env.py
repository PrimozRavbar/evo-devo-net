import torch

from evo_devo_net import ActorCritic, Config, HyperNeuronEnv
from evo_devo_net.env import OP_NOOP, OP_PRUNE, OP_SET_B, OP_SET_W


def make(task="copy", B=4, **kw):
    cfg = Config()
    cfg.env.task = task
    for k, v in kw.items():
        setattr(cfg.env, k, v)
    env = HyperNeuronEnv(cfg.env, B, torch.device("cpu"), seed=0)
    return cfg, env


def noop(env):
    return (torch.full((env.B, env.N), OP_NOOP), torch.zeros(env.B, env.N, dtype=torch.long),
            torch.zeros(env.B, env.N))


def test_shapes_and_empty_network():
    cfg, env = make()
    obs = env.reset()
    B, N = env.B, env.N
    assert obs["own"].shape == (B, N, env.own_dim)
    assert obs["cand"].shape == (B, N, N, env.cand_dim)
    assert obs["node"].shape == (B, N, env.node_dim)
    assert torch.allclose(env.G, torch.zeros(B))
    assert torch.allclose(env.D, torch.zeros(B, N))


def test_strip_placement():
    cfg, env = make()
    env.reset()
    w = cfg.env.strip_width
    assert (env.pos[:, :3, 0] <= w).all()
    assert (env.pos[:, 3, 0] >= 1 - w).all()


def test_copy_network_scores_and_difference_rewards():
    cfg, env = make(wire_cost=0.0)
    env.reset()
    op, tgt, val = noop(env)
    op[:, 0] = OP_SET_W   # input 0 -> output (index 3)
    tgt[:, 0] = 3
    val[:, 0] = 3.0
    env.step(op, tgt, val)
    expected = torch.tanh(torch.tensor(3.0))
    assert torch.allclose(env.task_score, expected.expand(env.B), atol=1e-5)
    assert (env.accuracy == 1).all()
    # removing input 0 or the output destroys the function; removing others changes nothing
    assert torch.allclose(env.D[:, 0], env.G, atol=1e-5)
    assert torch.allclose(env.D[:, 3], env.G, atol=1e-5)
    assert torch.allclose(env.D[:, 4:], torch.zeros(env.B, env.N - 4), atol=1e-6)


def test_wiring_cost_uses_abs_weight_times_distance():
    cfg, env = make(wire_cost=0.1)
    env.reset()
    op, tgt, val = noop(env)
    op[:, 5] = OP_SET_W
    tgt[:, 5] = 6
    val[:, 5] = -2.0
    env.step(op, tgt, val)
    assert torch.allclose(env.cost, 0.1 * 2.0 * env.dist[:, 5, 6], atol=1e-6)
    # D of agent 5 = minus its own wiring cost (it contributes nothing to the task)
    assert torch.allclose(env.D[:, 5], -env.cost, atol=1e-6)


def test_in_capacity_competition():
    cfg, env = make(max_in=2)
    env.reset()
    op, tgt, val = noop(env)
    op[:, 4:10] = OP_SET_W     # six hidden agents all target agent 20
    tgt[:, 4:10] = 20
    val[:, 4:10] = 1.0
    env.step(op, tgt, val)
    assert (env.E[:, :, 20].sum(1) == 2).all()
    _, set_mask, _ = env.masks()
    assert not set_mask[:, 11, 20].any()            # full: no new connection allowed
    winners = env.E[:, 4:10, 20]
    assert set_mask[:, 4:10, 20][winners].all()     # winners may still change their weight


def test_out_budget_prune_and_bias():
    cfg, env = make(max_out=2)
    env.reset()
    for target in (10, 11):
        op, tgt, val = noop(env)
        op[:, 5], tgt[:, 5], val[:, 5] = OP_SET_W, target, 1.0
        env.step(op, tgt, val)
    op_mask, set_mask, prune_mask = env.masks()
    assert set_mask[:, 5].sum(1).eq(2).all()       # only existing connections remain settable
    op, tgt, val = noop(env)
    op[:, 5], tgt[:, 5] = OP_PRUNE, 10
    op[:, 7], val[:, 7] = OP_SET_B, -1.5
    env.step(op, tgt, val)
    assert not env.E[:, 5, 10].any() and env.E[:, 5, 11].all()
    assert torch.allclose(env.bias[:, 7], torch.full((env.B,), -1.5))


def test_inputs_cannot_receive_or_set_bias():
    cfg, env = make()
    env.reset()
    op_mask, set_mask, _ = env.masks()
    assert not set_mask[:, :, :3].any()
    assert not op_mask[:, :3, OP_SET_B].any()


def test_cycles_are_allowed():
    cfg, env = make(wire_cost=0.0)
    env.reset()
    op, tgt, val = noop(env)
    op[:, 10], tgt[:, 10], val[:, 10] = OP_SET_W, 11, 1.0
    op[:, 11], tgt[:, 11], val[:, 11] = OP_SET_W, 10, 1.0
    op[:, 12], tgt[:, 12], val[:, 12] = OP_SET_W, 12, 1.0
    env.step(op, tgt, val)
    assert env.E[:, 10, 11].all() and env.E[:, 11, 10].all() and env.E[:, 12, 12].all()


def test_parity_solution_exists():
    """A hand-built network of tanh hyper-neurons computes 3-bit parity."""
    cfg, env = make("parity3", B=1, wire_cost=0.0, max_in=4, max_out=4)
    env.reset()
    # hidden h_k fires if at least k inputs are on: sum_x + bias
    # inputs are +-1, so sum in {-3,-1,1,3}; thresholds at -2, 0, 2
    W, b = env.W, env.bias
    for k, thr in zip((4, 5, 6), (-2.0, 0.0, 2.0)):
        for i in range(3):
            W[0, i, k] = 3.0
            env.E[0, i, k] = True
        b[0, k] = -3.0 * thr
    # parity = h1 - h2 + h3 (odd count -> positive)
    for k, s in zip((4, 5, 6), (3.0, -3.0, 3.0)):
        W[0, k, 3] = s
        env.E[0, k, 3] = True
    b[0, 3] = 0.0
    env._evaluate()
    assert env.accuracy.item() == 1.0


def test_model_act_and_evaluate_match():
    cfg, env = make("parity3")
    obs = env.reset()
    model = ActorCritic(env.own_dim, env.cand_dim, env.node_dim, cfg.model)
    op, tgt, u, logp, values = model.act(obs)
    assert values.shape == (env.B, env.N, 2)
    op_mask = obs["op_mask"]
    assert op_mask.gather(-1, op[..., None]).all()
    logp2, ent, _ = model.evaluate(obs, op, tgt, u)
    assert torch.allclose(logp, logp2, atol=1e-4)
    env.step(op, tgt, *model.decode(u, cfg.env.w_max))


def test_model_with_signalling():
    cfg, env = make("xor")
    cfg.model.signal_dim = 4
    cfg.model.signal_rounds = 2
    obs = env.reset()
    model = ActorCritic(env.own_dim, env.cand_dim, env.node_dim, cfg.model)
    op, tgt, u, logp, values = model.act(obs)
    logp2, ent, v2 = model.evaluate(obs, op, tgt, u)
    assert torch.allclose(logp, logp2, atol=1e-4)
    # signals are differentiable: agent i's loss reaches the signalling layers
    logp2.sum().backward()
    assert model.sig_out[0].weight.grad.abs().sum() > 0


def test_lifetime_learning_improves_and_keeps_topology():
    cfg, env = make("xor", B=2, wire_cost=0.0, learn_steps=0)
    env.reset()
    # xor topology with weak initial weights: inputs 0,1 -> hidden 4,5 -> output 3
    for i in (0, 1):
        for k in (4, 5):
            env.W[:, i, k] = 0.5 if k == 4 else -0.4
            env.E[:, i, k] = True
    for k in (4, 5):
        env.W[:, k, 3] = 0.3
        env.E[:, k, 3] = True
    env._evaluate()
    before = env.task_score.clone()
    env.cfg.learn_steps = 50
    env._evaluate()
    assert (env.task_score > before + 0.1).all()
    assert ((env.W_learned != 0) == env.E).all()          # no axon created or removed by learning


def test_migration_moves_hidden_agents_only():
    cfg, env = make("xor", allow_move=True, move_step=0.1)
    env.reset()
    pos0 = env.pos.clone()
    op_mask, _, _ = env.masks()
    from evo_devo_net.env import OP_MOVE
    assert op_mask[:, 4:, OP_MOVE].all() and not op_mask[:, :4, OP_MOVE].any()
    op, tgt, val = noop(env)
    op[:, 10] = OP_MOVE
    mv = torch.zeros(env.B, env.N, 2)
    mv[:, 10] = torch.tensor([1.0, -1.0])
    env.step(op, tgt, val, mv)
    moved = (env.pos - pos0).abs().sum(-1) > 0
    assert moved[:, 10].all() and moved.sum() <= env.B
    assert torch.allclose(env.dist[:, 10, 11], (env.pos[:, 11] - env.pos[:, 10]).norm(dim=-1))


def test_sparse_D_pays_exact_D_at_the_end():
    script = [  # (agent, op, target, value) per step
        [(0, OP_SET_W, 4, 1.0), (1, OP_SET_W, 4, 1.0), (2, OP_SET_W, 5, -1.0)],
        [(4, OP_SET_W, 3, 2.0), (5, OP_SET_W, 3, 1.5)],
        [(4, OP_SET_B, 0, -0.5), (6, OP_SET_W, 7, 1.0)],
        [(7, OP_SET_W, 3, -1.0)],
    ]
    results = {}
    for dense in (True, False):
        cfg, env = make("xor", B=2, learn_steps=5, dense_D=dense, growth_steps=len(script), wire_cost=0.01)
        env.reset(layout_seed=0)
        total = torch.zeros(env.B, env.N)
        for acts in script:
            op, tgt, val = noop(env)
            for i, o, j, v in acts:
                op[:, i], tgt[:, i], val[:, i] = o, j, v
            _, rG, rD, done, _ = env.step(op, tgt, val)
            total += rD
        results[dense] = (total, env.D.clone())
    assert torch.allclose(results[True][1], results[False][1], atol=1e-5)   # same exact final D_i
    assert torch.allclose(results[False][0], results[False][1], atol=1e-5)  # sparse: telescopes too
    assert torch.allclose(results[True][0], results[True][1], atol=1e-5)    # dense: telescopes


def _chemotaxis(env, w=3.0):
    """Hand-built forager: each compass sensor excites its direction and inhibits the opposite."""
    o = env.out_idx  # outputs: E, NE, N, NW, W, SW, S, SE, stay; sensors: centre, E, N, W, S
    for s, (pos, neg) in {1: (0, 4), 2: (2, 6), 3: (4, 0), 4: (6, 2)}.items():
        env.W[:, s, o + pos], env.E[:, s, o + pos] = w, True
        env.W[:, s, o + neg], env.E[:, s, o + neg] = -w, True


def test_forage_roles_and_empty_network_stands_still():
    cfg, env = make("forage", B=8, n_agents=16)
    env.reset()
    assert cfg.env.n_inputs == 5 and cfg.env.n_outputs == 9
    assert env.is_input.sum() == 5 and (env.role == 2).sum() == 9
    assert torch.allclose(env.G, torch.zeros(env.B), atol=1e-6)   # standing still scores 0


def test_forage_chemotaxis_finds_food_and_learning_helps():
    cfg, env = make("forage", B=32, n_agents=16, wire_cost=0.0, sensor_mode="weber", motor_frame="world")
    env.reset(layout_seed=0)
    _chemotaxis(env)
    env._evaluate()
    base = env.task_score.mean()
    assert base > 0.25 and env.accuracy.mean() > 0.6
    # with the (mirror-image, redundant) west sensor unwired, removing the east sensor hurts:
    # it has a positive difference reward
    env.E[:, 3], env.W[:, 3] = False, 0.0
    env._evaluate()
    assert env.D[:, 1].mean() > 0.01


def test_forage_learning_generalizes_and_trials_do_not_leak():
    torch.manual_seed(0)
    cfg, env = make("forage", B=32, n_agents=16, wire_cost=0.0, sensor_mode="weber", motor_frame="world")
    env.reset(layout_seed=0)
    o = env.out_idx
    # random dense sensor -> motor wiring: lifetime learning on experience trials improves the
    # score on separate test trials
    for s in range(5):
        env.W[:, s, o : o + 9] = 0.5 * torch.randn(env.B, 9)
        env.E[:, s, o : o + 9] = True
    env._evaluate()
    before = env.task_score.mean()
    env.cfg.learn_steps, env.cfg.learn_lr = 20, 2.0
    env._evaluate()
    assert env.task_score.mean() > before + 0.03
    # fresh trials at each evaluation: the scored trials change, the experience trials differ
    food = env.task.food.clone()
    env._evaluate()
    assert not torch.allclose(food, env.task.food)
    assert not torch.allclose(env.task.food, env.task.train_food)


def test_forage_local_sensing_needs_movement():
    """Local patch + egocentric moves: direction must come from comparing readings over time."""
    torch.manual_seed(0)
    # tonic sensors: a hidden agent holds the previous reading; turn left when food decreases
    cfg, env = make("forage", B=32, n_agents=16, wire_cost=0.0, w_max=15.0)
    env.reset(layout_seed=0)
    o, h = env.out_idx, env.out_idx + 9
    assert env.task.sense(torch.full((1, 1, 2), 0.3), torch.full((1, 1, 2), 0.6))[0].std() < 0.01
    env.bias[:, o] = 1.0
    env._evaluate()
    straight = env.task_score.mean()
    env.W[:, 0, h], env.E[:, 0, h] = 1.0, True
    env.W[:, 0, o + 2], env.E[:, 0, o + 2] = -10.0, True
    env.W[:, h, o + 2], env.E[:, h, o + 2] = 12.5, True
    env._evaluate()
    assert straight < 0 and env.task_score.mean() > 0.1
    # keep-best lifetime learning never makes a network worse on its experience trials
    Wm = env.W * env.E
    before = env.task.learn_loss(env, Wm, env.bias)
    env.cfg.learn_steps, env.cfg.learn_lr = 5, 2.0
    Wl, bl = env.learn(Wm, env.bias)
    assert (env.task.learn_loss(env, Wl, bl) <= before + 1e-6).all()
    # phasic sensor: one axon (decrease -> turn left) plus learning finds food
    cfg, env = make("forage", B=32, n_agents=16, wire_cost=0.0, w_max=10.0, local_phasic=1,
                    learn_steps=10, learn_lr=0.5)
    env.reset(layout_seed=0)
    o = env.out_idx
    env.bias[:, o] = 1.0
    env.W[:, 4, o + 2], env.E[:, 4, o + 2] = -5.0, True
    env._evaluate()
    assert env.task_score.mean() > 0.1


def test_gru_trunk_carries_memory_and_trains():
    from evo_devo_net import MAPPO
    cfg = Config()
    cfg.env.task, cfg.env.n_agents, cfg.env.growth_steps = "xor", 8, 3
    cfg.model.use_gru, cfg.model.gru_hidden = True, 32
    cfg.ppo.n_envs, cfg.ppo.epochs, cfg.ppo.minibatches = 4, 1, 1
    algo = MAPPO(cfg, torch.device("cpu"))
    obs = algo.env.reset()
    obs["hx"] = algo.model.init_hidden(4, 8, "cpu")
    op, tgt, u, logp, _ = algo.model.act(obs)
    h1 = algo.model.next_hx
    assert h1.shape == (4, 8, 32) and h1.abs().sum() > 0
    logp2, _, _ = algo.model.evaluate(obs, op, tgt, u)
    assert torch.allclose(logp, logp2, atol=1e-4)
    batch, _ = algo.rollout()
    assert batch["hx"].shape == (3, 4, 8, 32)
    assert batch["hx"][0].abs().sum() == 0 and batch["hx"][1].abs().sum() > 0
    algo.update(batch)
    algo.play()


def test_config_round_trip():
    from evo_devo_net import Config
    cfg = Config()
    cfg.env.task, cfg.env.local_phasic, cfg.model.use_gru, cfg.ppo.lr = "forage", 2, True, 1e-3
    back = Config.from_dict(cfg.to_dict())
    assert back == cfg
