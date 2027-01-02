"""Game RULES AS PROGRAMS, version 9: one learning list (docs/game_rules_as_programs.md, docs/game_one_list.md): one real vector, trained by ES, read as small programs (the rules) and two P-nets.
Every choice is read from 3 numbers: each option has a fixed random code, the nearest one is taken."""
import numpy as np

HP, SP, GP = 16, 6, 12                                       # memory places of an HN, a synapse, the whole net
MORE = 96                                                    # the P-nets may grow to KHID + MORE hidden units; N / P in the fitness decides if that pays
KIN, KHID, KOUT, KINDS, SOUT = 16, 32, 4, 16, 2              # P-nets: inputs, hidden units, values written; action kinds
OPS = ("off", "lin", "mul", "div", "min", "max", "abs", "tanh", "clip", "sin", "exp", "log", "step", "mix", "noise", "const",
       "in", "out", "near", "all", "glob", "copy", "prod")
OP = {n: k for k, n in enumerate(OPS)}
COMMON = list(range(16)) + [OP["copy"]]
COLLECT = [OP[x] for x in ("in", "out", "near", "all")]
WHO = ("net", "hn", "syn", "cut", "act")                     # who runs a line of LEARN; cut: the synapse P-net (adds to places, may cut), act: the HN P-net and the action it picks
ALLOWED = dict(STEP=COMMON + COLLECT + [OP["glob"]], net=COMMON + [OP["all"], OP["prod"]], hn=COMMON + COLLECT + [OP["prod"]], syn=COMMON + [OP["prod"]])
ALLOWED["cut"] = ALLOWED["act"] = COMMON                     # for these only on / off counts
SLOTS = dict(STEP=10, LEARN=48)
READ = 3 * HP + GP                                           # the one table of readable places: own, receiving HN, sender, global (global place 0 = 1)
ROW, LROW = 3 * 4 + 2, 3 * 6 + 2                             # STEP: op, place written, two places read, two constants; LEARN: who, op, place written, three places read, two constants
ROWS = dict(STEP=ROW, LEARN=LROW)
KROW = 1 + 1 + HP + 1 + 1 + 4 + 2 + 5 + 7                    # one action kind, see decode
MISC = ("n0", "dev", "dev_steps", "ticks", "call_a", "call_b", "tgt_a", "tgt_b", "src_a", "src_b", "sampled", "vote_pow", "near", "noise", "cut_b")
PRICES = ("input", "syn", "far", "far_pow", "keep_syn", "keep_far", "keep_hn", "child", "gift", "call", "active", "signal", "signal_far", "cut", "income", "reward", "right", "debt", "move", "stretch")
"""g-costs: what things cost INSIDE the game, all evolved, any sign, 0 = free (the old rule). An HN pays from a place of its own (the purse; which place evolves, and the policy can read it).
input / syn: a new synapse from an input / an HN; far: its extra price over the whole grid, x (distance / grid side)^exp(far_pow); keep_*: per learning step for each synapse (by distance) and HN;
child, gift: a division, and what the parent hands over to each child; call: one call of the HN P-net; active: x |output|; signal: each in / out / near / all line of LEARN, signal_far: x its reach / grid side;
cut: a synapse cut by the HN; income: per learning step; reward: x the reward; right: x H3 (+1 its option was answered, -1 another);
move: per move, x its length / grid side; stretch: x the growth of an axon / grid side (negative growth pays back);
debt: how far below 0 the purse may go for a purchase (starts at 5). Prices within .1 of 0 count as 0, so that the small noise of the ES does not switch everything on."""
SENSES = ("crowd", "len_in", "len_out", "moved")
"""SPACE: HNs and inputs have a position on a grid (never shown to the policy). All evolved, written as differences from a start value:
side of the grid; radius within which the first HNs are put, of the ring of the inputs, distance of a child from its parent; view: side of a neighbourhood (all log scale);
follow: how much of a change of distance an axon's length takes over per learning step (1: length = distance, 0: keeps the length it was made with); pull_in / pull_out: share of a move by which the senders / receivers
of the moving HN are dragged along (mean over the HNs that pull). length: if > 0, ln(1 + length of the axon) is written into a place of the synapse, for any rule to use. SENSES, each if > 0, into a place of the HN:
ln(1 + HNs in its neighbourhood), mean ln(1 + length) of its incoming / outgoing synapses, ln(1 + length of its last move)."""
SPACE0 = dict(side=np.log(1024), spread=np.log(16), ring=np.log(16), child=np.log(2), view=np.log(4), follow=1.0, pull_in=0.0, pull_out=0.0, length=-0.5, **{n: -0.5 for n in SENSES})
SHAPES = [(n, (k, ROWS[n])) for n, k in SLOTS.items()] + [("KINDS", (KINDS, KROW)), ("misc", (len(MISC),)), ("call_p", (3,)), ("tgt_p", (3,)), ("src_p", (3,)), ("curve", (3,)),
          ("reset", (HP,)), ("birth", (HP,)), ("sbirth", (SP,)),
          ("Hin", (KIN, 3)), ("Hon", (KHID,)), ("HA", (KHID, KIN + 1)), ("HB", (KOUT + KINDS, KHID + 1)), ("Hto", (KOUT, 3)),
          ("Sin", (KIN, 3)), ("Son", (KHID,)), ("SA", (KHID, KIN + 1)), ("SB", (SOUT + 1, KHID + 1)), ("Sto", (SOUT, 3)),
          ("REACH", (KINDS, 8)),
          ("GCOST", (len(PRICES) + 3,)), ("SPACE", (len(SPACE0),)), ("SPACEp", (1 + len(SENSES), 3)),
          ("MOVE", (KINDS, 10)),                             # what a kind of action moves by, see decode
          ("Hon2", (MORE,)), ("HA2", (MORE, KIN + 1)), ("HB2", (KOUT + KINDS, MORE)), ("Son2", (MORE,)), ("SA2", (MORE, KIN + 1)), ("SB2", (SOUT + 1, MORE))]     # more hidden units, off at first                             # how far a kind looks for partners, see decode. Last, so that older genomes are read by adding zeros (the old rule)
DIM = sum(int(np.prod(s)) for _, s in SHAPES)
BASE = sum(int(np.prod(s)) for n, s in SHAPES[:[n for n, _ in SHAPES].index("REACH")])                 # length of the genomes of version 9 at its start


def _spread(k, r):
    """k points spread evenly on a sphere (they push each other away), in random order: every option is about equally likely for a random choice. Blind to what the options are."""
    v = r.normal(size=(k, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for t in range(600):
        d = v[:, None] - v[None]
        f = (d / (np.sum(d ** 2, -1, keepdims=True) + 1e-9) ** 2).sum(1)
        f -= (f * v).sum(1, keepdims=True) * v
        v += 0.5 / np.sqrt(k) * (1 - t / 600) * f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9).max()
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


_c = np.random.default_rng(20261231)
CODES = {n: _spread(k, _c) for n, k in dict(op=len(OPS), H=HP, S=SP, G=GP, HX=HP + GP + 1, SX=SP + 2 * HP + GP + 1, curve=4, who=len(WHO), R=READ).items()}
"""HX / SX: what an input of the HN / synapse P-net may read: nothing, own place, (synapse: place of the receiving HN, of the sender), global place."""
AT, _k = {}, 0
for _n, _s in SHAPES:
    AT[_n] = (_k, _k + int(np.prod(_s)), _s)
    _k += int(np.prod(_s))


def part(th, n):
    i, j, s = AT[n]
    return th[i:j].reshape(s)


def pick(x, table, allowed=None):
    v = CODES[table] @ x
    if allowed is not None:
        v = np.where(np.isin(np.arange(len(v)), allowed), v, -np.inf)
    return int(np.argmax(v))


def decode(th):
    """The vector -> the rules as plain arrays. Same for every HN."""
    sig = lambda v: 1 / (1 + np.exp(-np.clip(v, -50, 50)))  # noqa: E731
    out = {}
    x = part(th, "STEP")
    I, K = np.zeros((len(x), 4), np.int64), np.zeros((len(x), 2))
    for q, r in enumerate(x):
        op = pick(r[:3], "op", ALLOWED["STEP"])
        I[q] = op, pick(r[3:6], "H"), pick(r[6:9], "G" if OPS[op] == "glob" else "H"), pick(r[9:12], "S" if OPS[op] in ("in", "out") else "H")
        K[q] = np.clip(r[12:], -20, 20)
    out["STEP"] = (I[I[:, 0] > 0], K[I[:, 0] > 0])
    x = part(th, "LEARN")
    I, K = np.zeros((len(x), 6), np.int64), np.zeros((len(x), 2))
    for q, r in enumerate(x):
        w = pick(r[:3], "who")
        I[q] = w, pick(r[3:6], "op", ALLOWED[WHO[w]]), pick(r[6:9], "H") % (GP, HP, SP, 1, 1)[w], pick(r[9:12], "R"), pick(r[12:15], "R"), pick(r[15:18], "R")
        K[q] = np.clip(r[18:], -20, 20)
    out["LEARN"] = (I[I[:, 1] > 0], K[I[:, 1] > 0])
    k = part(th, "KINDS")
    e = np.exp(k[:, 20:24] - k[:, 20:24].max(1, keepdims=True))
    out["kinds"] = np.c_[k[:, 0], np.floor(np.exp(np.clip(k[:, 1], -5, 6))), k[:, 2:18] > 0, k[:, 18] > 0, np.floor(np.exp(np.clip(k[:, 19], -5, 8))), np.cumsum(e / e.sum(1, keepdims=True), 1),
                         k[:, 24], np.exp(np.clip(k[:, 25], -20, 3)), [pick(r[26:29], "S") for r in k], k[:, 29], k[:, 30] > 0, [pick(r[31:34], "H") for r in k], k[:, 34], k[:, 35] > 0, k[:, 36] > 0, np.exp(np.clip(k[:, 37], -20, 4))]
    k = part(th, "REACH")                                    # own short distance, its stretch towards the whole net (fixed part + part read from a place of the HN), shape of the distances, hops
    near = np.round(np.exp(np.clip(part(th, "misc")[MISC.index("near")] + k[:, 0], 0, np.log(1e7))))
    out["kinds"] = np.c_[out["kinds"], near, np.clip(k[:, 1], -20, 20), np.clip(k[:, 2], -20, 20), [pick(r, "H") for r in k[:, 5:8]], np.exp(np.clip(k[:, 3], -3, 3)), np.clip(np.round(2 * np.exp(np.clip(k[:, 4], -9, 9))), 1, 16)]
    soft = lambda v: np.sign(v) * np.maximum(np.abs(v) - 0.1, 0)  # noqa: E731
    k = part(th, "MOVE")                                     # share of the way to the mean of its senders, of its receivers, of its neighbours (< 0: away), a random step and the last move again; all x (1 + a + b x place)
    out["kinds"] = np.c_[out["kinds"], np.clip(soft(k[:, :5]), -5, 5), np.clip(k[:, 5:7], -20, 20), [pick(r, "H") for r in k[:, 7:10]]]
    v = {n: x + y for (n, x), y in zip(SPACE0.items(), part(th, "SPACE"))}
    cells = lambda x, hi: float(np.exp(np.clip(x, 0, np.log(hi))))  # noqa: E731
    side = np.round(cells(v["side"], 1e6))
    out["space"] = np.array([side, min(cells(v["spread"], 1e6), side), min(cells(v["ring"], 1e6), side / 2), min(cells(v["child"], 1e6), side), min(np.round(cells(v["view"], 1e6)), side), np.clip(v["follow"], 0, 1),
                             np.clip(soft(v["pull_in"]), -1, 1), np.clip(soft(v["pull_out"]), -1, 1), v["length"] > 0, *[v[n] > 0 for n in SENSES], 2 + pick(part(th, "SPACEp")[0], "S") % (SP - 2), *[pick(r, "H") for r in part(th, "SPACEp")[1:]]])
    m = dict(zip(MISC, part(th, "misc")))
    big = lambda v, lo, hi: float(np.clip(np.round(np.exp(min(v, 25.0))), lo, hi))  # noqa: E731
    out["misc"] = np.array([big(m["n0"], 1, 1e7), big(m["dev"], 1, 1e6), big(m["dev_steps"], 20, 1e7), big(m["ticks"], 1, 32), m["call_a"], m["call_b"], m["tgt_a"], m["tgt_b"], m["src_a"], m["src_b"],
                            float(m["sampled"] > 0), sig(m["vote_pow"]), big(m["near"], 1, 1e7), np.exp(min(m["noise"], 3.0)), m["cut_b"],
                            pick(part(th, "call_p"), "H"), pick(part(th, "tgt_p"), "H"), pick(part(th, "src_p"), "H"), pick(part(th, "curve"), "curve")])
    k = part(th, "GCOST")
    v = k[:len(PRICES)]
    out["gcost"] = np.r_[np.clip(soft(v), -20, 20), pick(k[len(PRICES):], "H")]
    out["gcost"][PRICES.index("debt")] = np.clip(5 + v[PRICES.index("debt")], 0, 40)
    out["gcost"][PRICES.index("far_pow")] = np.exp(np.clip(k[PRICES.index("far_pow")], -3, 3))
    out["reset"], out["birth"], out["sbirth"] = part(th, "reset") > 0, np.clip(part(th, "birth"), -20, 20), np.clip(part(th, "sbirth"), -20, 20)
    if any(v != 0 for n, v in zip(PRICES, out["gcost"]) if n not in ("far_pow", "debt")):
        out["reset"][int(out["gcost"][-1])] = False          # as soon as anything has a price the purse is kept from clip to clip
    for n, t, to in (("H", "HX", "H"), ("S", "SX", "S")):
        pin, on = np.array([pick(r, t) for r in part(th, n + "in")]), np.r_[part(th, n + "on"), part(th, n + "on2")] > 0
        use = np.flatnonzero(pin > 0)
        A, B = np.r_[part(th, n + "A"), part(th, n + "A2")][on], part(th, n + "B")
        B = np.c_[B[:, :-1], part(th, n + "B2"), B[:, -1]]
        out[n + "net"] = (pin[use] - 1, np.ascontiguousarray(np.c_[A[:, use], A[:, -1]]), np.ascontiguousarray(np.c_[B[:, :-1][:, on], B[:, -1]]), np.array([pick(r, to) for r in part(th, n + "to")]))
    return out


def in_use(r):
    """P in use: numbers of instructions, action kinds and P-net weights that are on."""
    return int(6 * len(r["STEP"][0]) + 8 * len(r["LEARN"][0]) + r["kinds"].size + sum(r[n][1].size + r[n][2].size + len(r[n][0]) + len(r[n][3]) for n in ("Hnet", "Snet")) + len(r["misc"]) + 2 * HP + SP + len(r["gcost"]) + len(r["space"]))


def show(r):
    """The programs as text."""
    def at(k, w):
        if k >= 3 * HP:
            return f"g{k - 3 * HP}"
        if w == "net":
            return f"g{k % GP}"
        return f"h{k % HP}" if w == "hn" else f"s{k % SP}" if k < HP else f"{'to' if k < 2 * HP else 'from'}{k % HP}"
    s = ["STEP: " + "; ".join(f"{i[1]}={OPS[i[0]]}({i[2]},{i[3]},{k[0]:.2f},{k[1]:.2f})" for i, k in zip(*r["STEP"]))]
    q = []
    for i, k in zip(*r["LEARN"]):
        w, op = WHO[i[0]], OPS[i[1]]
        q.append(w if w in ("cut", "act") else f"{w} {dict(net='g', hn='h', syn='s')[w]}{i[2]}={op}({at(i[3], w)},{at(i[4], w)}{',' + at(i[5], w) if op == 'prod' else ''},{k[0]:.2f},{k[1]:.2f})")
    g = r["gcost"]
    s.append(f"G-COSTS (purse h{int(g[-1])}): " + ", ".join(f"{n} {v:.2f}" for n, v in zip(PRICES, g) if v != dict(far_pow=1, debt=5).get(n, 0)))
    g, k = r["space"], r["kinds"]
    s.append(f"G-COSTS SPACE: side {g[0]:.0f} spread {g[1]:.0f} ring {g[2]:.0f} child {g[3]:.1f} view {g[4]:.0f} follow {g[5]:.2f} pull {g[6]:.2f} {g[7]:.2f} length {f's{int(g[13])}' if g[8] else 'not seen'} senses "
             + (", ".join(f"{n} h{int(p)}" for n, x, p in zip(SENSES, g[9:13], g[14:]) if x) or "none") + "; moves: " + (", ".join(f"kind {q}: {np.round(x[40:47], 2).tolist()} h{int(x[47])}" for q, x in enumerate(k) if np.any(x[40:45] != 0)) or "none"))
    return "\n".join(s + ["LEARN: " + "; ".join(q)])


def put(th, prog, slot, op, to, a=0, b=0, c1=0.0, c2=0.0):
    """Writes one instruction of STEP into a genome (start genomes and tests)."""
    assert prog == "STEP"
    part(th, prog)[slot] = np.r_[CODES["op"][OP[op]], CODES["H"][to], CODES["G" if op == "glob" else "H"][a], CODES["S" if op in ("in", "out") else "H"][b], c1, c2]


def line(th, slot, who, op="copy", to=0, a=0, b=0, c=0, c1=0.0, c2=0.0):
    """Writes one line of LEARN (start genomes: only the lines `cut` and `act`; tests; CONTROL). a, b, c: numbers in the table of readable places."""
    part(th, "LEARN")[slot] = np.r_[CODES["who"][WHO.index(who)], CODES["op"][OP[op]], CODES["H"][to], CODES["R"][a], CODES["R"][b], CODES["R"][c], c1, c2]


M0 = dict(n0=3.47, dev=6.6, dev_steps=8.0, ticks=0.0, call_a=0.0, call_b=-1.0, tgt_a=0.0, tgt_b=-3.5, src_a=0.0, src_b=2.0, sampled=1.0, vote_pow=3.0, near=2.1, noise=-2.0, cut_b=6.0)


def start(seed, plain=False):
    """Random genome. Not plain: the declared start programs (weighted sum -> tanh -> output -> vote; kinds that wire, divide, vote), all free to evolve away. No learning rule in either. All random: no line is given."""
    r = np.random.default_rng(seed)
    th = longer(r.normal(size=BASE) * 0.3)                   # everything is free and the reach is short at first
    part(th, "misc")[:] = [M0[k] for k in MISC]
    for n in SLOTS:                                          # codes have length 1; most random slots are off
        part(th, n)[:, :-2] = r.normal(size=(SLOTS[n], ROWS[n] - 2)) * 0.6
        off, o = r.random(SLOTS[n]) < 0.8, 0 if n == "STEP" else 3
        part(th, n)[off, o:o + 3] = CODES["op"][0]
    part(th, "Hin")[:], part(th, "Sin")[:] = r.normal(size=(KIN, 3)) * 0.6, r.normal(size=(KIN, 3)) * 0.6
    for n in ("Hon", "Son"):
        part(th, n)[:] = np.where(np.arange(KHID) < 4, 0.3, -0.3)
    k = part(th, "KINDS")
    k[:, 1], k[:, 18], k[:, 19], k[:, 30], k[:, 25] = -0.5, -0.5, -0.5, -0.5, -1.0     # kinds do little at first
    k[:, 2:18], k[:, 36], k[:, 37] = -0.5, -0.5, -3.0
    if plain:
        k[:, 1] += r.normal(size=KINDS); k[:, 18] += 0.3 * r.normal(size=KINDS); k[:, 36] += r.normal(size=KINDS); k[:, 37] += 2 * r.normal(size=KINDS); k[:, 19] += 2.5 * r.normal(size=KINDS)  # noqa: E702
        return th
    for q, who in zip(r.permutation(SLOTS["LEARN"])[:2], ("cut", "act")):     # without an action line no net can grow; anywhere in the list
        line(th, q, who)
    part(th, "birth")[2] = -1.0                              # a new HN does not vote
    put(th, "STEP", 0, "in", 5, 0, 0)
    put(th, "STEP", 1, "tanh", 0, 5, 0, 1.0, 0.0)
    put(th, "STEP", 2, "copy", 1, 0)
    part(th, "STEP")[3:, :3] = CODES["op"][0]
    k[0, 19], k[0, 0] = 2.4, 1.5                             # wires 11
    k[1, 1], k[1, 0] = 0.2, -1.5                             # divides
    for q in (2, 3, 4, 5):                                   # votes: writes a random number into the option place (wrapped at the number of options)
        k[q, 31:34], k[q, 34], k[q, 35], k[q, 36], k[q, 37], k[q, 0] = CODES["H"][2], 25.0, -0.5, 0.5, 2.0, 0.0
    return th


def _choices():
    """Where the 3-number choices sit in the vector."""
    i = [AT[n][0] + q * ROWS[n] + 3 * k for n in SLOTS for q in range(SLOTS[n]) for k in range((ROWS[n] - 2) // 3)] + [AT["KINDS"][0] + q * KROW + k for q in range(KINDS) for k in (26, 31)]
    i += [AT[n][0] for n in ("call_p", "tgt_p", "src_p", "curve")] + [AT[n][0] + 3 * q for n in ("Hin", "Hto", "Sin", "Sto") for q in range(AT[n][2][0])] + [AT["REACH"][0] + 8 * q + 5 for q in range(KINDS)] + [AT["GCOST"][0] + len(PRICES)] + [AT["SPACEp"][0] + 3 * q for q in range(1 + len(SENSES))] + [AT["MOVE"][0] + 10 * q + 7 for q in range(KINDS)]
    return np.array(i)[:, None] + np.arange(3)


CH = _choices()


def _numbers():
    """The plain numbers of the game: everything but choices and the weights of the P-nets."""
    i = np.concatenate([np.arange(*AT[n][:2]) for n in ("STEP", "LEARN", "KINDS", "misc", "reset", "birth", "sbirth", "REACH", "GCOST", "SPACE", "MOVE", "Hon", "Son", "Hon2", "Son2")])
    return np.setdiff1d(i, CH)


NUM = _numbers()
_b = np.array([next(n for n, (i, j, _) in AT.items() if i <= k < j) for k in NUM])
NUMP = 1 / np.array([(_b == n).sum() for n in _b])           # chance to be moved: every block alike, whatever its size
NUMP /= NUMP.sum()


def longer(th):
    """A genome from before REACH, GCOST or the additional hidden units: what is missing is added so that it behaves as it did. The purse starts at the last place."""
    k, r = len(th), np.random.default_rng(1)
    th = np.r_[th, np.zeros(DIM - k)]
    if k <= AT["GCOST"][0]:
        part(th, "GCOST")[len(PRICES):] = 0.35 * CODES["H"][HP - 1]
        part(th, "SPACEp")[0], part(th, "SPACEp")[1:] = 0.35 * CODES["S"][SP - 1], 0.35 * CODES["H"][[11, 12, 13, 14]]
    if k <= AT["Hon2"][0]:                                   # off; small random weights, so that a unit does something once it is switched on
        th[AT["Hon2"][0]:] = r.normal(size=DIM - AT["Hon2"][0]) * 0.3
        part(th, "Hon2")[:] = part(th, "Son2")[:] = -0.3
    return th


def rescale(th, size):
    """Only the direction of a choice matters, so its length is free: kept at `size`, so ES steps can always still flip it. Changes no rule."""
    th = th.copy()
    n = np.linalg.norm(th[CH], axis=1, keepdims=True)
    th[CH] *= np.where(n > 0, size / np.maximum(n, 1e-9), 1)
    return th
