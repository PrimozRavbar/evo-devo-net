"""GAME GENE (--game-gene 1): ES evolves the game (the rules between HNs) together with the policy.

Genome = [theta_super | q]. theta_super = the base game's policy with every optional head present
(--gate, --gate-syn, --in-gate, then the --mi, --twocomp and --offer blocks appended in that order);
unused heads stay idle. q (Q reals) is perturbed antithetically in the same ES (own sigma --gg-sigma)
and selected by the same rule as theta. Each evaluation decodes q -> game Cfg, extracts that game's
policy theta from theta_super (pure index selection) and plays the decoded game with the unchanged
game code. USER 2026-12-27: every rule between HNs may be a gene; the only limit is the framework (the
policy decides every net change in every game; local obs + dopamine; no backprop; no scripted wiring).

REGISTRY: one line per gene. g(name, choices) = categorical (argmax over len(choices) logits), or
binary when choices == (0, 1) (one real, on iff > 0); r(name, lo, hi) = real lo + (hi - lo) sigmoid,
rounded to 6 decimals. By default a gene sets the Cfg field `name`; `put(d, v, base)` overrides that
(d = the Cfg dict being decoded, base = the base Cfg of this grid) and `get(base)` gives the base
game's value (q0 = encode of the base values decodes exactly to the base game; asserted).
Decoding applies the genes in REGISTRY order, then fix() resolves conflicts (documented there).
Not genes (not rules between HNs): the task and its data, the policy architecture (hidden, syn_head,
syn_hidden: they set P), the readout (fit_alpha). Game rules not yet genes (they change the policy's
input / output shapes or conflict with an in_vec base): delay, stf, w_budget, obs_ema, birth_order."""
from dataclasses import fields

import numpy as np

from . import game as G
from .policy import CUT, DIE, DIVIDE, EDIT_W, SET_BIAS, SET_LEAK, WIRE

NOT_GAME = ("task", "hidden", "syn_head", "syn_hidden", "fit_alpha", "n_val", "mg_horizon", "mg_nval",
            "auto_L", "auto_L_test", "icl_d", "icl_k", "dyck_k", "dyck_m", "dyck_T", "par_n", "par_tau",
            "par_T", "suite", "forage_mode", "tasks", "sq_fit", "sq_val", "n_seed_out", "out_cols", "xtasks", "xt_k")
assert set(NOT_GAME) <= {f.name for f in fields(G.Cfg)}
MARGIN = 0.5
OBS_NAMES = ("mean", "sd", "lag1", "lagL", "src_corr_mean", "src_corr_max", "u_corr", "is_input",
             "fan_in", "fan_out", "sum_w", "density", "leak", "age", "bias", "sum_wu")
SYN_NAMES = ("w", "corr", "lag1_corr", "src_mean", "src_sd", "src_fanout", "is_u")


class Gene:
    def __init__(self, name, kind, choices, put=None, get=None):
        self.name, self.kind, self.choices = name, kind, choices
        self.put = put or (lambda d, v, base: d.__setitem__(name, v))
        self.get = get or (lambda base: getattr(base, name))
        self.n = len(choices) if kind in ("cat", "vec") else 1


def g(name, choices, put=None, get=None):
    return Gene(name, "bin" if tuple(choices) == (0, 1) else "cat", tuple(choices), put, get)


def r(name, lo, hi, put=None, get=None):
    return Gene(name, "real", (lo, hi), put, get)


def v(name, init, on, put=None):
    """Evolved rule-function params (raw reals, own sigma --gf-sigma): Cfg field `name` = tuple(q slice)
    when the switch field `on` is set in the decoded game, else () (rule off; base value)."""
    init = np.asarray(init, np.float64)
    return Gene(name, "vec", init, put=put or (lambda d, z, b: d.__setitem__(name, tuple(z) if d[on] else ())),
                get=lambda b: np.asarray(getattr(b, name)) if len(getattr(b, name)) else init)


def _bit(field, i):
    """Binary gene 'feature / op i enabled' -> bit i of the off-mask Cfg field."""
    def put(d, v, base):
        d[field] = (d[field] & ~(1 << i)) | ((1 - v) << i)

    return put, (lambda base: 1 - ((getattr(base, field) >> i) & 1))


_KEEP = {"minimal": ("mean", "sd", "is_input", "fan_in", "age"),
         "structural": ("is_input", "fan_in", "fan_out", "sum_w", "density", "leak", "age", "bias", "sum_wu"),
         "activity": ("mean", "sd", "lag1", "lagL", "src_corr_mean", "src_corr_max", "u_corr", "is_input")}
OBS_SETS = {"all": 0, **{k: sum(1 << i for i, n in enumerate(OBS_NAMES) if n not in v) for k, v in _KEEP.items()}}


def _model_put(d, v, base):
    d.update(mi=int(v == "mi"), twocomp=int(v == "twocomp"), offer=8 if v == "offer" else 0)


def _model_get(base):
    return "mi" if base.mi else "twocomp" if base.twocomp else "offer" if base.offer else "plain"


REGISTRY = [
    # grid shape (aspect, same area) and development length (x base T_d of this grid)
    g("aspect", (1, 2), put=lambda d, v, b: d.update(H=b.H // v, W=b.W * v), get=lambda b: 1),
    g("T_d_mult", (0.5, 1.0, 2.0), put=lambda d, v, b: d.update(T_d=int(round(b.T_d * v))), get=lambda b: 1.0),
    # density / reach
    g("FI", (8, 16, 32, 64, 128)),
    g("R", (2, 4, 8, 0), put=lambda d, v, b: d.update(R=v or max(d["H"], d["W"])),
      get=lambda b: b.R if b.R < max(b.H, b.W) else 0),                   # 0 = full grid
    g("sel_stab", (0, 1)),
    g("wire_lam", (2.0, 4.0, 8.0)),
    g("wire_tries", (8, 16, 32)),
    # neuron model and its constants
    g("model", ("plain", "mi", "twocomp", "offer"), put=_model_put, get=_model_get),
    g("M", (8, 16, 32), put=lambda d, v, b: d.update(offer=v if d["offer"] else 0),
      get=lambda b: b.offer or 8),
    g("gate_syn", (0, 1)),
    g("in_gate", (0, 1)),
    r("WMAX", 1.0, 4.0),
    r("W_WIRE", 0.25, 2.0),
    r("DW", 0.1, 1.0),
    r("IN0", 0.25, 1.0),
    # call rate, observation window, gating
    g("K", (25, 50, 100, 200)),
    g("WIN", (6, 10, 16)),
    g("gate", (0, 1)),
    g("gate_win", (4, 8)),
    g("cheap_hash", (0, 1)),
    # birth: seed net
    g("n_seed_in", (4, 8, 16)),
    g("n_seed_hid", (4, 8, 16)),
    # input layout
    g("in_layout", ("full", "group")),
    g("in_cols", (0.25, 0.5, 1.0), put=lambda d, v, b: d.update(in_cols=max(1, int(round(v * d["W"])))),
      get=lambda b: b.in_cols / b.W),
    g("in_C", (1, 5, 13)),
    # observations: each HN obs feature and each base synapse feature on / off
    *[g(f"obs_{n}", (0, 1), *_bit("obs_off", i)) for i, n in enumerate(OBS_NAMES)],
    *[g(f"syn_{n}", (0, 1), *_bit("syn_off", i)) for i, n in enumerate(SYN_NAMES)],
    # actions: each op enabled / disabled (NOOP always on; EDIT_W also covers EDIT_SYN and per-synapse
    # edits, CUT also per-synapse cuts)
    # EVOLVED RULE FUNCTIONS. Neuron model: nm_k state channels, update / message function nm_par (see
    # game.Net._nm_core; init = plain leaky tanh). Observation: obs_proj = evolved linear projection of
    # the obs bank [obs | own state channels | dopamine] (init [I | 0]).
    g("nm_k", (0, 1, 2, 4)),
    g("nm_act", tuple(G.NM_ACTS)),                                       # neuron activation preset
    v("nm_par", G.nm_init(), "nm_k"),   # starts at the plain leaky tanh; no built-in oscillator / timescale
    g("obs_proj_on", (0, 1), put=lambda d, x, b: d.__setitem__("_obs_proj_on", x), get=lambda b: int(len(b.obs_proj) > 0)),
    v("obs_proj", np.hstack([np.eye(G.OBS_DIM), np.zeros((G.OBS_DIM, G.BANK_X))]).ravel(), "_obs_proj_on"),
    # signals between HNs (in the obs bank), birth placement, observation-set presets
    g("signal", ("none", "nbr", "field")),
    r("field_decay", 0.5, 0.99),
    g("birth", ("box", "near", "far", "amount")),
    g("obs_set", tuple(OBS_SETS), put=lambda d, x, b: d.__setitem__("_obs_set", x), get=lambda b: "all"),
    *[g(f"op_{n}", (0, 1), *_bit("op_off", o)) for n, o in
      (("DIVIDE", DIVIDE), ("WIRE", WIRE), ("CUT", CUT), ("EDIT_W", EDIT_W), ("SET_BIAS", SET_BIAS),
       ("SET_LEAK", SET_LEAK), ("DIE", DIE))],
    # closed-loop tasks (devnet/closed.py): the policy keeps calling during the scored episodes (lifelong)
    g("lifelong", (0, 1)),
    # I/O layout: input-region and motor-region HNs cannot DIE (refused, counted as fail)
    g("protect_io", (0, 1)),
    # motor readout (discrete closed-loop tasks): argmax (0) or softmax sampling at a fixed temperature
    g("motor_temp", (0.0, 0.1, 0.3, 1.0)),
]
Q = sum(x.n for x in REGISTRY)
_IDX = {x.name: k for k, x in enumerate(REGISTRY)}
assert len({x.name for x in REGISTRY}) == len(REGISTRY)


NM_TASKS = ("charlm", "shd", "gsc", "seqcls",  # shd: per-sample Net.frozen() (game.shd_query)
            "fourrooms", "doorkey8", "memory13", "waterworld",   # closed loop: live Net.step (nm path)
            "breakout", "freeway", "crafter", "xtask")           # xtask: members are seqcls / closed loop


def fix(d, base):
    """Conflict rules (deterministic, applied after the genes): mi / offer / in_gate / in_layout group
    need --in-vec in the base game (else plain / 0 / full); nm_k > 0 -> twocomp heads, no mi / offer (nm only on NM_TASKS); in_gate needs gate_syn; offer -> sel_stab 0;
    in_layout group needs in_C | din (else in_C 1, which always divides); seed sizes <= H; in_cols <= W;
    obs_set ORs its mask into obs_off; signal != none -> obs projection on (identity start if the gene's
    projection is off); nm_act only with nm_k > 0 (else tanh). --task xtask: in_C and the closed-loop
    in_cols clamp are resolved per member (devnet/xtask.py), not here.
    (The game reads gate_win as min(gate_win, WIN).)"""
    d["obs_off"] |= OBS_SETS[d["_obs_set"]]
    if d["signal"] != "none":             # signals are read through the obs bank
        d["obs_proj"] = d["obs_proj"] or tuple(REGISTRY[_IDX["obs_proj"]].choices)
    if not d["nm_k"]:
        d["nm_act"] = "tanh"
    if base.task not in NM_TASKS:         # evolved neuron: tasks scored through Net.frozen() only
        d["nm_k"], d["nm_par"] = 0, ()
    if d["nm_k"]:                         # evolved neuron uses the twocomp heads (tag, rate r)
        d.update(twocomp=1, mi=0, offer=0)
    if not base.in_vec:
        d.update(mi=0, offer=0, in_gate=0, in_layout="full")
    if not d["gate_syn"]:
        d["in_gate"] = 0
    if d["offer"]:
        d["sel_stab"] = 0
    if d["in_layout"] != "full" and base.task != "xtask" and G.input_dim_for(base) % d["in_C"]:
        d["in_C"] = 1
    d["n_seed_in"], d["n_seed_hid"] = min(d["n_seed_in"], d["H"]), min(d["n_seed_hid"], d["H"])
    d["in_cols"] = min(d["in_cols"], d["W"])
    if base.task in NM_TASKS[4:-1]:       # closed loop: input region must not reach the motor region
        d["in_cols"] = max(1, min(d["in_cols"], d["W"] - d["out_cols"] - 1))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def base_values(base):
    return {x.name: x.get(base) for x in REGISTRY}


def encode(vals):
    """q that decodes to vals (categorical margin MARGIN, binaries +-MARGIN, reals exact)."""
    q = []
    for x in REGISTRY:
        v = vals[x.name]
        if x.kind == "vec":
            q += np.asarray(v, np.float64).ravel().tolist()
        elif x.kind == "cat":
            z = np.zeros(x.n)
            if v not in x.choices:
                raise ValueError(f"gene {x.name}: base value {v} not in {x.choices}")
            z[x.choices.index(v)] = MARGIN
            q += z.tolist()
        elif x.kind == "bin":
            q.append(MARGIN if v else -MARGIN)
        else:
            lo, hi = x.choices
            s = (v - lo) / (hi - lo)
            q.append(float(np.log(s / (1 - s))))
    return np.array(q)


def raw_decode(q):
    """q -> {gene name: value} (before fix)."""
    q = np.asarray(q, np.float64)
    assert q.size == Q, q.size
    out, k = {}, 0
    for x in REGISTRY:
        z = q[k:k + x.n]
        if x.kind == "vec":
            out[x.name] = z.copy()
        elif x.kind == "cat":
            out[x.name] = x.choices[int(np.argmax(z))]
        elif x.kind == "bin":
            out[x.name] = int(z[0] > 0)
        else:
            lo, hi = x.choices
            out[x.name] = round(float(lo + (hi - lo) * _sig(z[0])), 6)
        k += x.n
    return out


def check_base(cfg):
    """The base game must be a syn-head game the gene can extend."""
    assert cfg.syn_head and not cfg.mi and not cfg.offer and not cfg.twocomp, \
        "--game-gene: base game must be --syn-head 1 without --mi / --offer / --twocomp"
    assert cfg.delay == 0 and not cfg.stf and not cfg.obs_ema and cfg.w_budget <= 0 \
        and not cfg.birth_order, "--game-gene: no delay / stf / obs-ema / w-budget / birth-order in the base"


def decode(q, base):
    """q, base Cfg (one grid) -> decoded game Cfg. Non-game fields stay the base's (asserted)."""
    vals = raw_decode(q)
    d = base.dict()
    for x in REGISTRY:
        x.put(d, vals[x.name], base)
    fix(d, base)
    cfg = G.Cfg(**{k: x for k, x in d.items() if not k.startswith("_")})
    assert all(getattr(cfg, k) == getattr(base, k) for k in NOT_GAME), "gene changed a non-game field"
    return cfg


def model_of(cfg):
    return "mi" if cfg.mi else "twocomp" if cfg.twocomp else f"offer{cfg.offer}" if cfg.offer else "plain"


def short(cfg):
    """Compact decoded-game string."""
    return (f"{model_of(cfg)} {cfg.H}x{cfg.W} T_d{cfg.T_d} FI{cfg.FI} R{cfg.R} sel{cfg.sel_stab} "
            f"lam{cfg.wire_lam:g} tries{cfg.wire_tries} gs{cfg.gate_syn} ig{cfg.in_gate} K{cfg.K} "
            f"WIN{cfg.WIN} gate{cfg.gate} gw{cfg.gate_win} ch{cfg.cheap_hash} seed{cfg.n_seed_in}/"
            f"{cfg.n_seed_hid} {cfg.in_layout} incols{cfg.in_cols} inC{cfg.in_C} WMAX{cfg.WMAX:.2f} "
            f"WW{cfg.W_WIRE:.2f} DW{cfg.DW:.2f} IN0{cfg.IN0:.2f} obs_off{cfg.obs_off:#x} syn_off"
            f"{cfg.syn_off:#x} op_off{cfg.op_off:#x} nm_k{cfg.nm_k} {cfg.nm_act} obs_proj{int(len(cfg.obs_proj) > 0)} sig {cfg.signal} birth {cfg.birth}"
            + (f" ll{cfg.lifelong} pio{cfg.protect_io} mt{cfg.motor_temp:g}" if cfg.n_seed_out else ""))


class GeneSpace:
    """Superset theta layout and the per-evaluation resolve (decode + extract)."""

    def __init__(self, base):
        check_base(base)
        self.base = base
        full = dict(gate_syn=1, in_gate=1, gate=1, mi=0, twocomp=0, offer=0, sel_stab=0)
        self.sb = G.spec_for(G.Cfg(**{**base.dict(), **full}))           # base layout, all base heads
        self.Pb = self.sb.P
        ext = {}
        for m, kw in (("mi", dict(mi=1)), ("twocomp", dict(twocomp=1)), ("offer", dict(offer=8))):
            s = G.spec_for(G.Cfg(**{**base.dict(), **full, **kw}))
            assert s.P_base == self.Pb
            ext[m] = s.ext_init()
        self.ext_init = ext
        self.off, k = {}, self.Pb
        for m in ("mi", "twocomp", "offer"):
            self.off[m] = (k, k + ext[m].size)
            k += ext[m].size
        self.Pt = k                                                      # superset theta size
        self.P = self.Pt + Q                                             # genome size
        self.q0 = encode(base_values(base))
        dq = decode(self.q0, base)
        bad = {k: (getattr(base, k), getattr(dq, k)) for k in base.dict() if getattr(base, k) != getattr(dq, k)}
        assert not bad, (f"q0 must decode to the base game; base value not representable by the gene "
                         f"(field: (base, decoded)) {bad}; e.g. in_C must be a gene choice dividing din "
                         f"{G.input_dim_for(base)}")

    def lift(self, th, q=None):
        """Base-game theta (size Pb, e.g. CLGRP s0) or a full genome -> genome; q default encode()."""
        th = np.asarray(th, np.float64).ravel()
        if th.size == self.P:
            return th.copy()
        if th.size != self.Pb:
            raise ValueError(f"--game-gene init theta P {th.size} != base P {self.Pb} or genome P {self.P}")
        return np.concatenate([th] + [self.ext_init[m] for m in ("mi", "twocomp", "offer")]
                              + [self.q0 if q is None else np.asarray(q, np.float64)])

    def sigma_vec(self, sigma, gg_sigma, gf_sigma=None):
        """sigma for the policy, gg_sigma for discrete / real genes, gf_sigma (default sigma) for the
        evolved rule-function params."""
        gf = float(sigma if gf_sigma is None else gf_sigma)
        return np.concatenate([np.full(self.Pt, float(sigma))]
                              + [np.full(x.n, gf if x.kind == "vec" else float(gg_sigma)) for x in REGISTRY])

    def p_split(self):
        nf = sum(x.n for x in REGISTRY if x.kind == "vec")
        return dict(policy=self.Pt, game_switches=Q - nf, game_functions=nf, total=self.P)

    def extract(self, genome, cfg):
        """Theta of the decoded game (index selection from the superset; no new values)."""
        sub = G.spec_for(cfg)
        parts = self.sb.unpack(np.asarray(genome[:self.Pb]))
        W1, b1, W2, b2, Vh, Vf, c1, V2, c2 = parts[:9]
        if not cfg.gate_syn:                       # op-head type logit is the last column;
            W2, b2, Vf = W2[:, :-1], b2[:-1], Vf[:-1]   # own-type syn feature is the last row
        if not cfg.gate:                           # no policy gate: op head has no EDIT_SYN logit
            e = self.sb.n_ops - 1                  # (last HN op of GATE_HN_OPS); gate params dropped
            W2, b2 = np.delete(W2, e, 1), np.delete(b2, e)
        if not cfg.in_gate:                        # syn-head type-flip output is the last column
            V2, c2 = V2[:, :-1], c2[:-1]
        out = [W1, b1, W2, b2, Vh, Vf, c1, V2, c2] + (list(parts[9:11]) if cfg.gate else [])
        th = np.concatenate([np.asarray(x).ravel() for x in out])
        m = model_of(cfg)
        m = "offer" if m.startswith("offer") else m
        if m != "plain":
            a, b = self.off[m]
            th = np.concatenate([th, genome[a:b]])
        assert th.size == sub.P, (th.size, sub.P)
        assert [tuple(s) for s in sub.shapes[:len(out)]] == [tuple(np.shape(x)) for x in out]
        return th, sub

    def resolve(self, genome, base):
        """genome, base Cfg of this grid -> (theta, cfg, spec) of the decoded game."""
        genome = np.asarray(genome, np.float64)
        assert genome.size == self.P
        cfg = decode(genome[self.Pt:], base)
        th, spec = self.extract(genome, cfg)
        return th, cfg, spec

    def q(self, genome):
        return np.asarray(genome)[self.Pt:]


# ---------------------------------------------------------------- train_devnet helpers (logging, I/O)
def load_genome(path, gs):
    """parents[0] of a *_ckpt.npz or a *_theta.npy: a base-game theta (lifted, q = q0) or a genome."""
    th = np.load(path)["parents"][0] if path.endswith(".npz") else np.load(path)
    return gs.lift(th)


def conf(gs, a):
    return {"genes": [(x.name, x.kind, list(x.choices)) for x in REGISTRY], "Q": Q, "P_theta_super": gs.Pt,
            "P_base": gs.Pb, "P_genome": gs.P, "P_split": gs.p_split(), "gg_sigma": a.gg_sigma,
            "gf_sigma": a.gf_sigma if a.gf_sigma > 0 else a.sigma, "margin": MARGIN,
            "q0_decodes_to": short(gs.base), "fix": fix.__doc__.split("\n")[0]}


def it_str(gs, es, cands, res, cfgs, fit_idx, K):
    """Per it: decoded game of the new top parent (first fitness size), population distribution of the
    decoded games (first fitness size), E/N of the old top parent and learn/fwd_dev per size, P."""
    from collections import Counter
    b0 = cfgs[fit_idx[0]]
    top = decode(gs.q(es.parents[0]), b0)
    pop = [decode(gs.q(c), b0) for c in cands]
    dist = []
    for f in ("nm_k", "nm_act", "signal", "birth", "model", "FI", "R", "K", "WIN", "gate", "gate_syn", "in_gate", "sel_stab", "H", "T_d",
              "n_seed_in", "n_seed_hid", "in_layout", "in_cols", "in_C", "obs_off", "syn_off", "op_off"):
        cnt = Counter(model_of(c) if f == "model" else getattr(c, f) for c in pop)
        if len(cnt) > 1 or f in ("model", "FI", "R"):
            dist.append(f"{f}{{" + ",".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=str)) + "}")
    SF = len(fit_idx)
    per = []
    for j, si in enumerate(fit_idx):
        rr = [res[(c * SF + j) * K + k] for c in range(len(cands)) for k in range(K)]
        t0 = [res[j * K + k] for k in range(K)]
        en = np.mean([r["E"] / max(r["N"], 1) for r in t0])
        per.append(f"size {cfgs[si].H}: top E/N {en:.2f} learn/fwd_dev "
                   f"{sum(r['learn'] for r in rr) / sum(r['fwd_dev'] for r in rr):.3f}")
    sub = gs.extract(es.parents[0], top)[1].P
    return (f" | gg top [{short(top)}] P {gs.p_split()} (decoded policy P {sub}) | gg pop "
            + " ".join(dist) + " | gg " + " ; ".join(per))


def test_str(gs, th, cfgs, rts):
    return "game-gene TEST " + " ".join(
        f"size {c.H}: [{short(decode(gs.q(th), c))}] E/N {x['E'] / max(x['N'], 1):.2f} learn/fwd_dev "
        f"{x['learn'] / x['fwd_dev']:.3f}" for c, x in zip(cfgs, rts)) + f" | P genome {gs.P} (game q {Q})"
