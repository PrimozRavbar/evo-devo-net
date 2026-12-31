"""Game RULES AS PROGRAMS (docs/game_rules_as_programs.md): one real vector, trained by ES, read as small programs (the rules) and two P-nets.
Every choice is read from 3 numbers: each option has a fixed random code, the nearest one is taken."""
import numpy as np

HP, SP, GP = 16, 6, 12                                       # memory places of an HN, a synapse, the whole net
KIN, KHID, KOUT, KINDS, SOUT = 16, 32, 4, 16, 2              # P-nets: inputs, hidden units, values written; action kinds
OPS = ("off", "lin", "mul", "div", "min", "max", "abs", "tanh", "clip", "sin", "exp", "log", "step", "mix", "noise", "const",
       "in", "out", "near", "all", "glob", "read_t", "read_s", "copy")
OP = {n: k for k, n in enumerate(OPS)}
COMMON = list(range(16)) + [23]
ALLOWED = dict(STEP=COMMON + [OP[x] for x in ("in", "out", "near", "all", "glob")], HN=COMMON + [OP[x] for x in ("in", "out", "near", "all", "glob")],
               REWARD=COMMON + [OP["all"]], SYN=COMMON + [OP[x] for x in ("read_t", "read_s", "glob")])
SLOTS = dict(STEP=10, REWARD=16, HN=24, SYN=12)
OWN = dict(STEP=HP, HN=HP, REWARD=GP, SYN=SP)                # places a program writes
ROW = 3 * 4 + 2                                              # op, place written, two places read, two constants
KROW = 1 + 1 + HP + 1 + 1 + 4 + 2 + 5 + 7                    # one action kind, see decode
MISC = ("n0", "dev", "dev_steps", "ticks", "call_a", "call_b", "tgt_a", "tgt_b", "src_a", "src_b", "sampled", "vote_pow", "near", "noise", "cut_b")
SHAPES = [(n, (k, ROW)) for n, k in SLOTS.items()] + [("KINDS", (KINDS, KROW)), ("order", (4,)), ("misc", (len(MISC),)), ("call_p", (3,)), ("tgt_p", (3,)), ("src_p", (3,)), ("curve", (3,)),
          ("reset", (HP,)), ("birth", (HP,)), ("sbirth", (SP,)),
          ("Hin", (KIN, 3)), ("Hon", (KHID,)), ("HA", (KHID, KIN + 1)), ("HB", (KOUT + KINDS, KHID + 1)), ("Hto", (KOUT, 3)),
          ("Sin", (KIN, 3)), ("Son", (KHID,)), ("SA", (KHID, KIN + 1)), ("SB", (SOUT + 1, KHID + 1)), ("Sto", (SOUT, 3))]
DIM = sum(int(np.prod(s)) for _, s in SHAPES)
_c = np.random.default_rng(20261231)
CODES = {n: _c.normal(size=(k, 3)) for n, k in dict(op=len(OPS), H=HP, S=SP, G=GP, HX=HP + GP + 1, SX=SP + 2 * HP + GP + 1, curve=4).items()}
CODES = {n: v / np.linalg.norm(v, axis=1, keepdims=True) for n, v in CODES.items()}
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
    for n in SLOTS:
        x, own = part(th, n), {"STEP": "H", "HN": "H", "REWARD": "G", "SYN": "S"}[n]
        I, K = np.zeros((len(x), 4), np.int64), np.zeros((len(x), 2))
        for q, r in enumerate(x):
            op = pick(r[:3], "op", ALLOWED[n])
            ta = {"glob": "G", "read_t": "H", "read_s": "H"}.get(OPS[op], "H" if n == "REWARD" and OPS[op] == "all" else own)
            I[q] = op, pick(r[3:6], own), pick(r[6:9], ta), pick(r[9:12], "S" if OPS[op] in ("in", "out") else own)
            K[q] = np.clip(r[12:], -20, 20)
        keep = I[:, 0] > 0
        out[n] = (I[keep], K[keep])
    k = part(th, "KINDS")
    e = np.exp(k[:, 20:24] - k[:, 20:24].max(1, keepdims=True))
    out["kinds"] = np.c_[k[:, 0], np.floor(np.exp(np.clip(k[:, 1], -5, 6))), k[:, 2:18] > 0, k[:, 18] > 0, np.floor(np.exp(np.clip(k[:, 19], -5, 8))), np.cumsum(e / e.sum(1, keepdims=True), 1),
                         k[:, 24], np.exp(np.clip(k[:, 25], -20, 3)), [pick(r[26:29], "S") for r in k], k[:, 29], k[:, 30] > 0, [pick(r[31:34], "H") for r in k], k[:, 34], k[:, 35] > 0, k[:, 36] > 0, np.exp(np.clip(k[:, 37], -20, 4))]
    out["order"] = np.argsort(part(th, "order"), kind="stable")
    m = dict(zip(MISC, part(th, "misc")))
    big = lambda v, lo, hi: float(np.clip(np.round(np.exp(min(v, 25.0))), lo, hi))  # noqa: E731
    out["misc"] = np.array([big(m["n0"], 1, 1e7), big(m["dev"], 1, 640), big(m["dev_steps"], 20, 6400), big(m["ticks"], 1, 32), m["call_a"], m["call_b"], m["tgt_a"], m["tgt_b"], m["src_a"], m["src_b"],
                            float(m["sampled"] > 0), sig(m["vote_pow"]), big(m["near"], 1, 1e7), np.exp(min(m["noise"], 3.0)), m["cut_b"],
                            pick(part(th, "call_p"), "H"), pick(part(th, "tgt_p"), "H"), pick(part(th, "src_p"), "H"), pick(part(th, "curve"), "curve")])
    out["reset"], out["birth"], out["sbirth"] = part(th, "reset") > 0, np.clip(part(th, "birth"), -20, 20), np.clip(part(th, "sbirth"), -20, 20)
    for n, t, to in (("H", "HX", "H"), ("S", "SX", "S")):
        pin, on = np.array([pick(r, t) for r in part(th, n + "in")]), part(th, n + "on") > 0
        use = np.flatnonzero(pin > 0)
        A, B = part(th, n + "A")[on], part(th, n + "B")
        out[n + "net"] = (pin[use] - 1, np.ascontiguousarray(np.c_[A[:, use], A[:, -1]]), np.ascontiguousarray(np.c_[B[:, :-1][:, on], B[:, -1]]), np.array([pick(r, to) for r in part(th, n + "to")]))
    return out


def in_use(r):
    """P in use: numbers of instructions, action kinds and P-net weights that are on."""
    return int(sum(6 * len(r[n][0]) for n in SLOTS) + r["kinds"].size + sum(r[n][1].size + r[n][2].size + len(r[n][0]) + len(r[n][3]) for n in ("Hnet", "Snet")) + len(r["misc"]) + 4 + 2 * HP + SP)


def show(r):
    """The programs as text."""
    s = []
    for n in SLOTS:
        s.append(n + ": " + "; ".join(f"{i[1]}={OPS[i[0]]}({i[2]},{i[3]},{k[0]:.2f},{k[1]:.2f})" for i, k in zip(*r[n])))
    return "\n".join(s)


def put(th, prog, slot, op, to, a=0, b=0, c1=0.0, c2=0.0):
    """Writes one instruction into a genome (start genomes and tests)."""
    own = {"STEP": "H", "HN": "H", "REWARD": "G", "SYN": "S"}[prog]
    ta = {"glob": "G", "read_t": "H", "read_s": "H"}.get(op, "H" if prog == "REWARD" and op == "all" else own)
    part(th, prog)[slot] = np.r_[CODES["op"][OP[op]], CODES[own][to], CODES[ta][a], CODES["S" if op in ("in", "out") else own][b], c1, c2]


M0 = dict(n0=3.47, dev=6.6, dev_steps=8.0, ticks=0.0, call_a=0.0, call_b=-1.0, tgt_a=0.0, tgt_b=-3.5, src_a=0.0, src_b=2.0, sampled=1.0, vote_pow=3.0, near=2.1, noise=-2.0, cut_b=6.0)


def start(seed, plain=False):
    """Random genome. Not plain: the declared start programs (weighted sum -> tanh -> output -> vote; kinds that wire, divide, vote), all free to evolve away. No learning rule in either."""
    r = np.random.default_rng(seed)
    th = r.normal(size=DIM) * 0.3
    part(th, "misc")[:] = [M0[k] for k in MISC]
    for n in SLOTS:                                          # codes have length 1; most random slots are off
        part(th, n)[:, :12] = r.normal(size=(SLOTS[n], 12)) * 0.6
        off = r.random(SLOTS[n]) < 0.8
        part(th, n)[off, :3] = CODES["op"][0]
    part(th, "Hin")[:], part(th, "Sin")[:] = r.normal(size=(KIN, 3)) * 0.6, r.normal(size=(KIN, 3)) * 0.6
    for n in ("Hon", "Son"):
        part(th, n)[:] = np.where(np.arange(KHID) < 4, 0.3, -0.3)
    k = part(th, "KINDS")
    k[:, 1], k[:, 18], k[:, 19], k[:, 30], k[:, 25] = -0.5, -0.5, -0.5, -0.5, -1.0     # kinds do little at first
    k[:, 2:18], k[:, 36], k[:, 37] = -0.5, -0.5, -3.0
    if plain:
        k[:, 1] += r.normal(size=KINDS); k[:, 18] += 0.3 * r.normal(size=KINDS); k[:, 36] += r.normal(size=KINDS); k[:, 37] += 2 * r.normal(size=KINDS); k[:, 19] += 2.5 * r.normal(size=KINDS)  # noqa: E702
        return th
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
    i = [AT[n][0] + q * ROW + 3 * k for n in SLOTS for q in range(SLOTS[n]) for k in range(4)] + [AT["KINDS"][0] + q * KROW + k for q in range(KINDS) for k in (26, 31)]
    i += [AT[n][0] for n in ("call_p", "tgt_p", "src_p", "curve")] + [AT[n][0] + 3 * q for n in ("Hin", "Hto", "Sin", "Sto") for q in range(AT[n][2][0])]
    return np.array(i)[:, None] + np.arange(3)


CH = _choices()


def rescale(th, size):
    """Only the direction of a choice matters, so its length is free: kept at `size`, so ES steps can always still flip it. Changes no rule."""
    th = th.copy()
    th[CH] *= size / np.maximum(np.linalg.norm(th[CH], axis=1, keepdims=True), 1e-9)
    return th
