"""Game RULES AS PROGRAMS: the torch copy of STEP does what the engine does, op by op; learning stays within its bound; genomes decode the same everywhere."""
import numpy as np
import pytest
import torch

from evo_devo_net.answer import train as TR
from evo_devo_net.rules import engine as e
from evo_devo_net.rules import genome as g
from evo_devo_net.rules import train as T
from evo_devo_net.tasks2 import standard

d = standard.load("iris")
D, L, C = d["X"].shape[2], d["X"].shape[1], d["C"]


def grown(th, s=0):
    r = g.decode(th)
    return r, e.develop(r, d["X"], d["y"], np.random.default_rng(s).integers(0, len(d["y"]), 200), C, s, 32 * TR.gru_ops(D, 16, C, L), 2e9)


@pytest.mark.parametrize("op", [x for x in g.OPS if x not in ("off", "noise", "prod")])
def test_each_op_same_in_engine_and_trainer(op):
    r, o = grown(g.start(0))
    H, S, src, tgt, G = o[:5]
    r0 = np.random.default_rng(1)
    H = r0.normal(size=H.shape); H[:, 4] = 1; H[:, 3] = 0  # noqa: E702
    S = r0.normal(size=S.shape); S[:, 1] = 1  # noqa: E702
    th = g.start(0)
    g.part(th, "STEP")[:, :3] = g.CODES["op"][0]
    g.put(th, "STEP", 0, op, 7, 5, 2 if op in ("in", "out") else 6, 0.7, 0.2)
    g.part(th, "reset")[:] = -1
    r = g.decode(th)
    assert len(r["STEP"][0]) == 1
    G = np.r_[1.0, 0, 0, 0, r0.normal(size=g.GP - 4)]
    net = T.Net((H, S, src, tgt, G), r, C, D)
    u = r0.normal(size=(1, D))
    W, s = net.begin(1)
    a = [x.detach().numpy()[0] for x in net.run(torch.as_tensor(u, dtype=torch.float32), W, s, 1)]
    H2 = H.copy()
    H2[:D, 0] = u[0]
    e.nodes(*r["STEP"], H2, S, G, src, tgt, len(src), len(H) - D, D, np.array([r["misc"][12], r["space"][0]]))
    np.testing.assert_allclose(np.array(a).T, H2[:, :g.HP], atol=2e-4)


@pytest.mark.parametrize("s", range(6))
def test_answers_same_and_bound(s):
    r, o = grown(g.start(s), s)
    net = T.Net(o, r, C, D)
    v = net(torch.as_tensor(d["Xv"][:200])).detach().numpy()
    if (o[0][D:, 2] >= 0).any():
        b, x = e.test(r, o, d["Xv"][:200], C), np.sort(v, 1)
        clear = x[:, -1] - x[:, -2] > 1e-3
        assert (v.argmax(1) == b)[clear].all()
    assert np.isfinite(o[0]).all() and np.isfinite(o[1]).all()


def test_genome():
    assert sum(int(np.prod(s)) for _, s in g.SHAPES) == g.DIM
    a, b = g.decode(g.start(3)), g.decode(g.start(3))
    assert g.show(a) == g.show(b) and g.in_use(a) < g.DIM


def test_rescale_changes_no_rule():
    for s in range(4):
        th = g.start(s, s % 2 == 1)
        a, b = g.decode(th), g.decode(g.rescale(th, 0.2))
        assert g.show(a) == g.show(b) and (a["misc"] == b["misc"]).all() and (a["kinds"] == b["kinds"]).all() and all((x == y).all() for n in ("Hnet", "Snet") for x, y in zip(a[n], b[n]))


def test_training_in_pieces_is_the_same_training(monkeypatch):
    r, o = grown(g.start(0))
    q = []
    for mem in (6e8, 4.0 * L * 5000):
        monkeypatch.setattr(T, "MEM", mem)
        torch.manual_seed(0)
        n = T.Net(o, r, C, D)
        e1 = T.effective(n, d["Xv"][:20])
        q.append((T.clips_curve(n, d, 0.01, 1, [0, 5], [(d["Xv"][:50], d["yv"][:50])])[0], [x.detach().numpy() for x in n.parameters()], e1))
    assert T.piece(n, L)[0] < 32
    np.testing.assert_allclose(q[0][2], q[1][2], rtol=1e-2)
    for a, b in zip(q[0][1], q[1][1]):
        np.testing.assert_allclose(a, b, atol=2e-3)
    torch.manual_seed(0)
    n = T.Net(o, r, C, D)
    b = TR.budget_curve(n, d, 0.01, 1, 0, 1, [0, 480], [(d["Xv"][:50], d["yv"][:50])])[0]
    np.testing.assert_allclose(b, q[0][0])


def test_fast_sum_is_the_same_sum():
    """The compiled sum over synapses and its gradient equal index_add, in both directions, and NaN stays NaN."""
    g = np.random.default_rng(0)
    N, D, E, B = 50, 4, 300, 7
    e = g.permutation(N * (D + N))[:E]
    tgt, src = e // (D + N), e % (D + N)
    for i, j, n, m in ((tgt, src, N, D + N), (src, tgt, D + N, N)):
        x0, w0 = torch.as_tensor(g.normal(size=(B, m)), dtype=torch.float32), torch.as_tensor(g.normal(size=E), dtype=torch.float32)
        k, out = T.by(i, j, n), []
        for fast in (0, 1):
            x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
            y = T.Sum.apply(x, w[k[0]], *k[1:]) if fast else torch.zeros(B, n).index_add(1, torch.as_tensor(i), x[:, torch.as_tensor(j)] * w)
            (y ** 3).sum().backward()
            out.append((y.detach(), x.grad, w.grad))
        for a, b in zip(*out):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
    x0[0, j[0]] = float("nan")
    assert torch.isnan(T.Sum.apply(x0, w0[k[0]], *k[1:])).any()


def test_parent_stays_unless_better():
    from evo_devo_net.rules import es, genome as Gn
    size, _, _, e = es.change(np.random.default_rng(0), 0.01, 60, Gn.DIM)
    L = np.linalg.norm(e, axis=1) / size / np.sqrt(Gn.DIM)
    assert L.min() > 0.6 and L.max() < 1.4                    # same length, spread over many or few numbers
    r = lambda v: dict(val=v, above=1.0, cost=1.0, eff=10.0, short=0.0)  # noqa: E731
    d, se = es.gain(es.better([[r(0.5), r(0.5 + x), r(0.5)] for x in (0.1, 0.12, 0.08, 0.1)], [100, 100, 100], [0.1] * 4, 0.1, 0.05))
    assert d[0] == 0 and d[2] == 0 and abs(d[1] - 1) < 1e-6 and d[1] > se[1]


def test_learning_list():
    """A written line reads back as written; HN, net and synapse lines compute what they say."""
    th = g.rescale(g.start(0), 0.35)
    g.part(th, "LEARN")[:, 3:6] = g.CODES["op"][0]
    gl, to, fr = 3 * g.HP, g.HP, 2 * g.HP
    g.line(th, 5, "syn", "prod", 0, gl + 1, to + 3, fr, 0.5)
    g.line(th, 2, "hn", "lin", 7, gl + 2, 6, 0, 2.0, 3.0)
    g.line(th, 9, "act")
    r = g.decode(th)
    I, K = r["LEARN"]
    assert [g.WHO[i[0]] for i in I] == ["hn", "syn", "act"] and I[1].tolist()[2:] == [0, gl + 1, to + 3, fr]
    H, G = np.random.default_rng(0).normal(size=(9, g.HP)), np.arange(g.GP) / 10.0
    H0, z = H.copy(), np.zeros(0, np.int64)
    e.hn_line(I[0], *K[0], H, np.zeros((0, g.SP)), G, z, z, 0, 7, 2, np.ones(2))
    np.testing.assert_allclose(H[:, 7], 2 * G[2] + 3 * H0[:, 6])
    assert e.place(to + 3, np.zeros(g.SP), H, G, 4, 1) == H[4, 3] and e.place(fr, np.zeros(g.SP), H, G, 4, 1) == H[1, 0] and e.place(gl + 1, np.zeros(g.SP), H, G, 4, 1) == G[1]
    G2 = G.copy()
    e.net_line(np.array([0, g.OP["prod"], 5, gl + 2, gl + 3, gl + 4]), 2.0, 0.0, G2, H, 2, 7)
    assert abs(G2[5] - (G[5] + 2 * G[2] * G[3] * G[4])) < 1e-12 and (np.delete(G2, 5) == np.delete(G, 5)).all()


def test_learning_from_reward_is_possible():
    """CONTROL: with a hand-written rule the net learns iris from the reward alone; with a wrong reward it does not."""
    th = g.start([0, 2])
    g.part(th, "LEARN")[:, 3:6] = g.CODES["op"][0]
    g.line(th, 0, "syn", "prod", 0, 3 * g.HP + 1, g.HP + 3, 2 * g.HP, 0.03)
    g.line(th, 3, "act")
    g.part(th, "misc")[g.MISC.index("tgt_b")] = 0.0
    r, a = g.decode(g.rescale(th, 0.35)), []
    i = standard.load("iris")
    for wrong in (False, True):
        q = [e.develop(r, i["X"], i["y"], np.random.default_rng(s).integers(0, len(i["y"]), 640), 3, s, 32 * TR.gru_ops(i["X"].shape[2], 16, 3, i["X"].shape[1]), 2e9, wrong) for s in range(12)]
        a.append(np.mean([(e.test(r, o, i["Xv"], 3) == i["yv"]).mean() for o in q]))
    assert a[0] > a[1] + 0.1


def test_es_changes():
    from evo_devo_net.rules import es
    rng = np.random.default_rng(0)
    size, used, used_n, x = es.change(rng, 0.005, 40, g.DIM, 2.0, 0.35, 3.0)
    far = (np.abs(x[:, g.NUM]) > 0.15).sum(1)
    assert (used_n[1::4] > 0).all() and (used_n[::2] == 0).all() and (used_n[3::4] == 0).all() and far[1::4].mean() > 1 > far[3::4].mean()
    assert (used[::2] > 0).all() and (used[1::2] == 0).all() and x.shape == (40, g.DIM)
    th = g.rescale(g.start(0), 0.35)
    n = [len(es.rules(g.decode(th)) ^ es.rules(g.decode(g.rescale(th + y, 0.35)))) for y in x]
    assert np.mean(n[::2]) > np.mean(n[1::2])
    u = es.sharp(rng.normal(size=24))
    assert abs(u.max() - 0.5) < 1e-3 and abs(u.sum() - 1) < 1e-9 and (u > 0).sum() <= 6
    assert abs(es.sharp(np.zeros(24)).sum() - 1) < 1e-9


def _space(move=None, prices=None, steps=300, **space):
    """A net whose kinds all wire to `near`, and where its HNs are."""
    th = g.start(0)
    g.part(th, "KINDS")[:, 20:24] = 0, 20, 0, 0
    for k, v in (move or {}).items():
        g.part(th, "MOVE")[:, k] = v
    for n, v in (prices or {}).items():
        g.part(th, "GCOST")[g.PRICES.index(n)] = v
    for n, v in space.items():
        if n[:5] == "reach":
            g.part(th, "REACH")[:, int(n[5:])] = v
        else:
            g.part(th, "SPACE")[list(g.SPACE0).index(n)] = v
    r, i = g.decode(th), standard.load("iris")
    o = e.develop(r, i["X"], i["y"], np.arange(steps) % len(i["y"]), 3, 1, 1e7, 2e8)
    D, H, S, src, tgt = i["X"].shape[2], *o[:4]
    P = H[:, g.HP:g.HP + 2]
    d = np.hypot(*(P[src] - P[D + tgt]).T)
    return dict(r=r, H=H, S=S, D=D, P=P[D:], inputs=P[:D], d=d, near=d[src >= D], kept=S[:, g.SP], learn=o[5][1] / o[5][0], src=src, tgt=tgt)


def test_reach_goes_from_next_door_to_the_whole_grid():
    small = dict(side=-3.5, spread=1.0)                      # a grid of 31 x 31
    a, b, s = _space(**small), _space(reach1=1, **small), _space(reach1=1, reach3=1.5, **small)
    assert len(a["P"]) > 20 and np.median(a["near"]) < np.median(b["near"])
    assert np.median(s["near"]) < np.median(b["near"])
    assert e.reach(8, 0.0, 1024.0) == 8 and abs(e.reach(8, 1.0, 1024.0) - 1024) < 1e-6 and 85 < e.reach(8, 0.5, 1024.0) < 95
    assert all((x["P"] >= 0).all() and (x["P"] < x["r"]["space"][0]).all() and (x["P"] == np.floor(x["P"])).all() for x in (a, b, s))


def test_hns_move_as_the_policy_says():
    still, to, away, rand = _space(), _space({0: 0.5}), _space({0: -0.5}), _space({3: 3.0})
    assert still["P"].std() > 0 and len(still["P"]) > 20
    assert to["d"].mean() < still["d"].mean() < away["d"].mean() and rand["P"].std(0).mean() > still["P"].std(0).mean()
    ang = 2 * np.pi * np.arange(still["D"]) / still["D"]     # inputs stay on their ring, whatever moves
    for x in (still, to, away, rand):
        np.testing.assert_array_equal(x["inputs"], np.floor(x["r"]["space"][0] / 2 + x["r"]["space"][2] * np.c_[np.cos(ang), np.sin(ang)]))
        np.testing.assert_allclose(x["kept"], x["d"], atol=1e-9)              # axons follow
    assert not np.any(still["H"][:, g.HP + 2:])
    no = _space({3: 3.0}, dict(move=20000.0))                # clipped at 20 per grid side: a move of 50 cells is about 1, more than nobody can pay for long
    assert np.abs(no["P"] - no["P"].mean(0)).mean() <= np.abs(rand["P"] - rand["P"].mean(0)).mean() + 3


@pytest.mark.parametrize("what", ["moves", "senses", "length", "prices"])
def test_learning_bound_holds_with_moves_senses_and_prices(what):
    th = g.start(0)
    if what == "moves":
        g.part(th, "MOVE")[:, 0], g.part(th, "MOVE")[:, 3], g.part(th, "SPACE")[6:8] = -0.2, 1.0, 1.0
    if what == "senses":
        g.part(th, "SPACE")[9:] = 1.0
    if what == "length":
        g.part(th, "SPACE")[8] = 1.0
    if what == "prices":
        g.part(th, "GCOST")[:len(g.PRICES)] = 0.11
    i = standard.load("iris")
    o = e.develop(g.decode(th), i["X"], i["y"], np.arange(5000) % len(i["y"]), 3, 1, 1e5, 2e9)
    assert o[5][1] <= 1.01 * o[5][0] and np.isfinite(o[0]).all() and np.isfinite(o[1]).all()


def test_axons_follow_and_are_felt_as_the_rules_say():
    half, none = _space({3: 3.0}, follow=-0.5, length=1.0), _space({3: 3.0}, follow=-1.0, length=1.0)
    assert np.abs(none["kept"] - none["d"]).mean() > 1       # the length it was made with
    assert np.abs(half["kept"] - half["d"]).mean() > 0
    q = int(half["r"]["space"][13])
    assert q > 1 and np.allclose(half["S"][:, q], np.log1p(half["S"][:, g.SP]), atol=1.5)
    x = _space(crowd=1.0)
    p = int(x["r"]["space"][14])
    assert x["H"][x["D"]:, p].max() > 0
    a, b = _space({3: 3.0}, dict(stretch=2.0)), _space({3: 3.0})
    pu = int(a["r"]["gcost"][-1])
    assert a["H"][a["D"]:, pu].std() > 0 and b["H"][b["D"]:, pu].std() < 1e-9


def test_partners_are_dragged_only_if_the_rule_says():
    a, b = _space({0: 0.3}, steps=150), _space({0: 0.3}, steps=150, pull_in=1.0, pull_out=1.0)
    assert len(a["P"]) > 5 and len(b["P"]) > 5 and not np.array_equal(a["P"][:5], b["P"][:5])


def test_squares_find_the_hns_of_a_place():
    H = np.zeros((203, g.HP + 4))
    H[:, g.HP:g.HP + 2] = np.random.default_rng(0).integers(0, 50, (203, 2))
    t, no, of, at, lst = e.squares(H, 3, 200, 7.0)
    q = [tuple(x) for x in (H[3:, g.HP:g.HP + 2] // 7).astype(int)]
    assert all((of[i] == of[j]) == (q[i] == q[j]) for i in range(200) for j in range(200)) and sorted(lst) == list(range(200))
    for x, y in ((3, 3), (30, 44), (49, 0)):
        k = e.who(t, no, at, lst, x, y, 7.0)
        assert (k < 0 and (x // 7, y // 7) not in q) or q[k] == (x // 7, y // 7)
    assert e.who(t, no, at, lst, 900, 900, 7.0) == -1


def test_near_reaches_the_same_in_training():
    r = np.random.default_rng(0)
    H, z = np.c_[r.normal(size=(43, g.HP)), r.integers(0, 64, (43, 2)), np.zeros((43, 2))], np.zeros(0, np.int64)
    for far in (0.0, 0.6, 1.0):
        I, K, X = np.array([[g.OP["near"], 5, 6, 0]]), np.array([[far, 0.0]]), H.copy()
        e.nodes(I, K, X, np.zeros((0, g.SP + 1)), np.zeros(g.GP), z, z, 0, 40, 3, np.array([8.0, 64.0]))
        net = type("o", (), dict(D=3, N=40, near=(8.0, 64.0), pos=H, same={}))()
        y = T.Net.collect(net, "near", torch.as_tensor(H[None, :, 6]), 0, None, far)[0].numpy()
        np.testing.assert_allclose(X[:, 5], y, atol=1e-6)
    np.testing.assert_allclose(X[3:, 5], [(H[3:, 6].sum() - H[3 + i, 6]) / 39 for i in range(40)], atol=1e-6)      # the whole grid: all others


def test_old_genomes_keep_their_rule():
    th = g.longer(g.start(0)[:g.BASE])
    r = g.decode(th)
    assert (th == g.start(0)).all() and len(r["Hnet"][1]) == 4 and (r["gcost"][:3] == 0).all() and (r["kinds"][:, 34] == r["misc"][12]).all() and (r["kinds"][:, 35:37] == 0).all() and (r["kinds"][:, 38] == 1).all() and (r["kinds"][:, 39] == 2).all()


def _priced(**price):
    th = g.start(0)
    for n, v in price.items():
        g.part(th, "GCOST")[g.PRICES.index(n)] = v
    r, i = g.decode(th), standard.load("iris")
    o = e.develop(r, i["X"], i["y"], np.arange(300) % len(i["y"]), 3, 1, 1e7, 2e8)
    D = i["X"].shape[2]
    N, far = len(o[0]) - D, o[2] >= D
    return dict(N=N, E=len(o[2]), purse=o[0][D:, g.HP - 1], far=np.mean([e.apart(o[0], a, D + b) for a, b in zip(o[2][far], o[3][far])]) if far.any() else 0, learn=o[5][1])


def test_g_costs_are_rules_of_the_game():
    free, no_syn, no_child, far, rich = _priced(), _priced(input=9, syn=9), _priced(child=9), _priced(far=20.0), _priced(income=5)
    assert (free["purse"] == g.part(g.start(0), "birth")[-1]).all() and free["E"] > 0      # nobody pays anything
    assert no_syn["E"] == 0 and no_child["N"] == int(g.decode(g.start(0))["misc"][0])       # who cannot pay does not get it
    assert far["far"] < free["far"] and far["E"] > 0                          # a price on distance makes near links
    assert rich["E"] > 0 and abs(rich["purse"]).max() <= e.LIM and rich["purse"].max() > 5
    assert (_priced(keep_hn=1)["purse"] < 0).any() and _priced(keep_hn=1)["N"] > 1          # debt never kills


def test_p_costs_are_the_fitness():
    from evo_devo_net.rules import es
    es.BAR["x"] = dict(units=[0, 1, 10], score=[0.1, 0.5, 0.9])
    assert es.bar("x", 1) == 0.5 and abs(es.bar("x", 10 ** 0.5) - 0.7) < 1e-9 and es.bar("x", 1e9) == 0.9
    a = dict(val=0.5, short=0.2, cost=3.0, above=1.0, eff=100.0)
    one = lambda **k: es.better([[a, dict(a, **k)]], [1000, 1000], np.array([0.1]), 0.1, 0.05, 0.25)[0, 1]  # noqa: E731
    assert abs(one(short=0.1) - 0.25) < 1e-9 and abs(one(cost=2.0) - 0.1) < 1e-9 and abs(one(eff=1000.0, cost=4.0) + 0.05) < 1e-9 and abs(one(val=0.6) - 1) < 1e-9
    f = es.fitness([a, dict(a, short=0.0), dict(a, short=0.4)], [1000] * 3, 0.1, 0.05, 0.25)
    assert f[1] > f[0] > f[2]


def test_p_nets_can_grow():
    th = g.start(0)
    a = g.decode(th)
    g.part(th, "Hon2")[:] = g.part(th, "Son2")[:] = 1
    b = g.decode(th)
    assert len(b["Hnet"][1]) == len(a["Hnet"][1]) + g.MORE and b["Hnet"][2].shape[1] == len(b["Hnet"][1]) + 1 and g.in_use(b) > g.in_use(a) + 2 * g.MORE
    i = standard.load("iris")
    o = e.develop(b, i["X"], i["y"], np.arange(100), 3, 1, 1e7, 2e8)
    assert o[5][1] <= 1.01 * o[5][0] + 1e7 and np.isfinite(o[0]).all()


def test_over_the_bound_is_as_far_below_the_gru_as_can_be(monkeypatch):
    from evo_devo_net.rules import es
    es.need("std_iris")
    monkeypatch.setitem(es.BAR, "std_iris", dict(units=[0, 1, 10], score=[0.3, 0.9, 1.0]))
    real = es.E.develop

    def dear(*a):
        o = real(*a)
        o[5][1] = 5 * o[5][0]
        return o
    monkeypatch.setattr(es.E, "develop", dear)
    r = es.life(g.start(0), "std_iris", 1, 20, 2e8)
    assert r["over"] == 1 and abs(r["short"] - 1.0) < 1e-9
