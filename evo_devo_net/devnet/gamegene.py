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
input / output shapes or conflict with an in_vec base): delay, stf, w_budget, obs_ema, birth_order.

TRY-AND-KEEP BASE (base --offer-tk > 0; every other base keeps the registry, genome and results it had): REGISTRY_TK = the
genes above plus the switches tk (try-and-keep offers), look (LOOK AGAIN LATER) and range (CHOOSE RANGE); q0 = the base's
own settings. tk 0: the plain game of the other genes (model starts at 'plain': WIRE, windowed features, no dopamine
observation). look and range need tk (else 0). A switch that is off removes its params from the decoded policy, so its outputs
are neither computed, charged nor used. See fix_tk for what tk 1 overrides.
theta_super = [plain base heads | mi | twocomp | offer | tk block]; the tk game shares every HN and synapse weight that means the
same in both games (HN obs 0-15, ops, amounts; synapse weight, corr, lag-1 corr, fan-out, is-input), the tk block holds
what only it has: dopamine row, drive-corr row, offer head (6 features), look params, range params. Heads the base does not have
start at 0 with biases that keep them quiet (IDLE)."""
from dataclasses import fields

import numpy as np

from . import game as G
from .policy import CUT, DIE, DIVIDE, EDIT_W, SET_BIAS, SET_LEAK, WIRE

NOT_GAME = ("task", "hidden", "syn_head", "syn_hidden", "fit_alpha", "n_val", "mg_horizon", "mg_nval",
            "auto_L", "auto_L_test", "icl_d", "icl_k", "dyck_k", "dyck_m", "dyck_T", "par_n", "par_tau",
            "par_T", "suite", "forage_mode", "tasks", "sq_fit", "sq_val", "n_seed_out", "out_cols", "xtasks", "xt_k", "xt_rank", "loco_len")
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


def _put_m(d, x, b):
    d["_M"] = x
    d["offer"] = x if d["offer"] else 0


def _switch(field):
    return g(field[0], (0, 1), put=lambda d, x, b: d.__setitem__(field[1], x and (field[2] or b.offer_tk)),
             get=lambda b: int(getattr(b, field[1]) > 0))


_TK = {"model": g("model", ("plain", "mi", "twocomp", "offer"), put=_model_put, get=lambda b: "plain"),        # used when tk is 0
       "M": g("M", (8, 16, 32), put=_put_m, get=lambda b: b.offer),
       "K": g("K", (25, 50, 100, 200, 250, 500)), "WIN": g("WIN", (6, 10, 16, 20))}
REGISTRY_TK = [_TK.get(x.name, x) for x in REGISTRY] + [_switch(z) for z in (("tk", "offer_tk", 0), ("look", "look", 1),
                                                                             ("range", "offer_range", 1))]
IDLE = dict(type=-4.0, flip=-4.0, gate=4.0)       # bias of heads a tk base does not have: drive type, no flip, gate open


def _put_size(d, v, b):
    d.update(H=int(d["H"] * v), W=int(d["W"] * v))


_EVO = {"aspect": [g("aspect", (1, 2, 4), put=lambda d, v, b: d.update(H=b.H // v, W=b.W * v), get=lambda b: 1),
                   g("size", (0.5, 1, 2, 4), put=_put_size, get=lambda b: 1)],
        "T_d_mult": [g("T_d_mult", (0.5, 1.0, 2.0, 4.0), put=lambda d, v, b: d.update(T_d=int(round(b.T_d * v))), get=lambda b: 1.0)],
        "M": [g("M", (4, 8, 16, 32), put=_put_m, get=lambda b: b.offer)],
        "in_layout": [g("in_layout", ("full", "group", "space"))],
        "range": [g("range", (0, 1), put=lambda d, x, b: d.__setitem__("offer_range", 2 * x), get=lambda b: int(b.offer_range > 0)),
                  g("offer_tries", (2, 4, 8, 16)), g("tk_every", (8, 16, 32, 64))]}
REGISTRY_EVO = [y for x in REGISTRY_TK for y in _EVO.get(x.name, [x])]   # --offer-range 2: grid size, growth time, candidate rules evolve

# --cell-k 1 at the start: the cell model evolves too (hidden states, activation, update and message numbers)
REGISTRY_CELL = REGISTRY_EVO + [g("cell_k", (1, 2, 4)), g("cell_act", tuple(G.NM_ACTS)), v("cell_par", G.nm_init(), "cell_k")]


def registry(base):
    if base.cell_k:
        assert base.offer_range == 2, "--cell-k with --game-gene: --offer-range 2"
        return REGISTRY_CELL
    if base.offer_range == 2:
        return REGISTRY_EVO
    return REGISTRY_TK if base.offer_tk else REGISTRY


Q = sum(x.n for x in REGISTRY)
_IDX = {x.name: k for k, x in enumerate(REGISTRY)}
assert len({x.name for x in REGISTRY}) == len(REGISTRY)


NM_LOOP = ("fourrooms", "doorkey8", "memory13", "waterworld", "breakout", "freeway", "crafter",
           "cheetah_fb", "cheetah_fb_pos", "cheetah_fb_body", "walker_fb", "cheetah_fb_newbody", "ant_fb", "hopper_fb")   # closed loop: live Net.step
NM_TASKS = ("charlm", "shd", "gsc", "gsc_g1", "gsc_g2", "gsc_g3", "gsc_g4", "gsc_g5", "seqcls",  # shd: per-sample Net.frozen()
            ) + NM_LOOP + ("xtask",)                                                             # (game.shd_query); xtask: both kinds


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
    if base.task in NM_LOOP:       # closed loop: input region must not reach the motor region
        d["in_cols"] = max(1, min(d["in_cols"], d["W"] - d["out_cols"] - 1))


def fix_tk(d):
    """After fix(), for a try-and-keep base. tk 0: look = range = 0. tk 1: the try-and-keep game defines its own offers, features and
    neuron, so M sets the offers per draw and these genes have no effect: model, gate, gate_syn, in_gate, nm_k / nm_par / nm_act,
    obs_proj, signal, sel_stab, the synapse-feature switches (its feature list is another one), protect_io (always 1)."""
    if not d["offer_tk"]:
        d.update(look=0, offer_range=0)
        return
    d.update(offer=d["_M"], mi=0, twocomp=0, gate=0, gate_syn=0, in_gate=0, nm_k=0, nm_par=(), nm_act="tanh", obs_proj=(),
             signal="none", sel_stab=0, syn_off=0, protect_io=1)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def base_values(base):
    return {x.name: x.get(base) for x in registry(base)}


def encode(vals):
    """q that decodes to vals (categorical margin MARGIN, binaries +-MARGIN, reals exact)."""
    q = []
    for x in REGISTRY_CELL if "cell_k" in vals else REGISTRY_EVO if "size" in vals else REGISTRY_TK if "tk" in vals else REGISTRY:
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


def raw_decode(q, reg=REGISTRY):
    """q -> {gene name: value} (before fix)."""
    q = np.asarray(q, np.float64)
    assert q.size == sum(x.n for x in reg), q.size
    out, k = {}, 0
    for x in reg:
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
    if cfg.offer_tk:
        assert not cfg.look_arm, "--game-gene: --look-arm is a control, not a game"
    assert cfg.syn_head and not cfg.mi and (cfg.offer_tk or not cfg.offer) and not cfg.twocomp, \
        "--game-gene: base game must be --syn-head 1 without --mi / --offer (except --offer-tk) / --twocomp"
    assert cfg.delay == 0 and not cfg.stf and not cfg.obs_ema and cfg.w_budget <= 0 \
        and not cfg.birth_order, "--game-gene: no delay / stf / obs-ema / w-budget / birth-order in the base"


def decode(q, base):
    """q, base Cfg (one grid) -> decoded game Cfg. Non-game fields stay the base's (asserted)."""
    return decode_vals(raw_decode(q, registry(base)), base)


def _used(c, base):
    """Try-and-keep bases: the decoded Cfg with every field its game never reads set to a constant (for GeneSpace.active)."""
    d = c.dict()
    if c.offer_tk:                                          # WIRE is a NOOP; lag-10 autocorrelation is always 0
        d.update(W_WIRE=0, obs_off=c.obs_off & ~(1 << OBS_NAMES.index("lagL")))
    if not c.gate:
        d["gate_win"] = 0
    if not c.sel_stab:
        d.update(wire_lam=0, wire_tries=0)
    if c.signal != "field":
        d["field_decay"] = 0
    if c.in_layout == "full":
        d["in_C"] = 0
    if base.task in ("shd", "seqcls") or base.task.startswith("gsc"):  # no motor HNs, scored frozen
        d.update(lifelong=0, motor_temp=0)
    elif base.task == "xtask":                              # in_C is fixed per member; no closed-loop / no discrete member
        from .trykeep import SPEECH
        ts = [t for t in base.xtasks.split(",") if t not in SPEECH]
        d["in_C"] = 0
        if not ts:
            d["lifelong"] = 0
        if not any(_discrete(t) for t in ts):
            d["motor_temp"] = 0
    elif not _discrete(base.task):
        d["motor_temp"] = 0
    d["cell_par"] = ()
    d["nm_par"], d["obs_proj"] = (), len(c.obs_proj) > 0    # their numbers are handled one by one
    return d


def _discrete(task):
    from evo_devo_net.tasks2 import closedloop as CLP
    return not CLP.is_closed(task) or CLP.TASKS[task]["discrete"]


def worst_ratio(rs):
    """learn/fwd_dev of one genome on its worst task: per task, summed over its evaluation developments rs."""
    ts = list(dict.fromkeys(t for r in rs for t in r.get("learn_by_task", {})))
    if not ts:
        return sum(r["learn"] for r in rs) / sum(r["fwd_dev"] for r in rs)
    by = {t: [r["learn_by_task"][t] for r in rs if t in r["learn_by_task"]] for t in ts}         # --xt-loco-seeds: not every task every seed
    return max(sum(x[0] for x in v) / sum(x[1] for x in v) for v in by.values())


INELIGIBLE = 1e6                                            # rank offset: every eligible genome comes first


def eligible_scores(sc, ratios, limit):
    """Scores for the ES ranking: genomes with learn/fwd_dev >= limit on some task rank below every other one (order among them
    kept). No other cost term. limit <= 0: off."""
    return np.asarray(sc, float) - INELIGIBLE * (np.asarray(ratios) >= limit) if limit > 0 else sc


def decode_vals(vals, base):
    """{gene: value} -> decoded game Cfg."""
    reg = registry(base)
    d = base.dict()
    for x in reg:
        x.put(d, vals[x.name], base)
    fix(d, base)
    if base.offer_tk:
        fix_tk(d)
    if d["cell_k"]:                                         # the evolved HN model replaces the older one (no batched frozen path)
        d.update(nm_k=0, nm_par=(), nm_act="tanh", twocomp=0 if d["nm_k"] else d["twocomp"])
    if d["cell_k"] and (d["gate_syn"] or d["mi"] or d["twocomp"]):        # these games have their own neuron
        d.update(cell_k=0, cell_act="tanh", cell_par=())
    cfg = G.Cfg(**{k: x for k, x in d.items() if not k.startswith("_")})
    assert all(getattr(cfg, k) == getattr(base, k) for k in NOT_GAME), "gene changed a non-game field"
    return cfg


def model_of(cfg):
    if cfg.offer_tk:
        return f"tk{cfg.offer}" + "+look" * cfg.look + ("+range" if cfg.offer_range == 1 else "+cands" * (cfg.offer_range > 0))
    return "mi" if cfg.mi else "twocomp" if cfg.twocomp else f"offer{cfg.offer}" if cfg.offer else "plain"


def short(cfg):
    """Compact decoded-game string."""
    return (f"{model_of(cfg)} {cfg.H}x{cfg.W} T_d{cfg.T_d} FI{cfg.FI} R{cfg.R} sel{cfg.sel_stab} "
            f"lam{cfg.wire_lam:g} tries{cfg.wire_tries} gs{cfg.gate_syn} ig{cfg.in_gate} K{cfg.K} "
            f"WIN{cfg.WIN} gate{cfg.gate} gw{cfg.gate_win} ch{cfg.cheap_hash} seed{cfg.n_seed_in}/"
            f"{cfg.n_seed_hid} {cfg.in_layout} incols{cfg.in_cols} inC{cfg.in_C} WMAX{cfg.WMAX:.2f} "
            f"WW{cfg.W_WIRE:.2f} DW{cfg.DW:.2f} IN0{cfg.IN0:.2f} obs_off{cfg.obs_off:#x} syn_off"
            f"{cfg.syn_off:#x} op_off{cfg.op_off:#x} nm_k{cfg.nm_k} {cfg.nm_act} obs_proj{int(len(cfg.obs_proj) > 0)} sig {cfg.signal} birth {cfg.birth}"
            + (f" cell{cfg.cell_k}{cfg.cell_act}" if cfg.cell_k else "") + (f" ll{cfg.lifelong} pio{cfg.protect_io} mt{cfg.motor_temp:g}" if cfg.n_seed_out else ""))


class GeneSpace:
    """Superset theta layout and the per-evaluation resolve (decode + extract)."""

    def __init__(self, base):
        check_base(base)
        if base.cell_k and not base.cell_par:
            base = G.Cfg(**{**base.dict(), "cell_par": tuple(G.nm_init())})
        self.base, self.reg = base, registry(base)
        self.Q = sum(x.n for x in self.reg)
        plain = dict(offer_tk=0, look=0, offer_range=0) if base.offer_tk else {}
        full = dict(gate_syn=1, in_gate=1, gate=1, mi=0, twocomp=0, offer=0, sel_stab=0, **plain)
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
        self.tk = None
        if base.offer_tk:                                                # tk block: dopamine row, drive row, offer / look / range
            self.tk = G.spec_for(G.Cfg(**{**base.dict(), "look": 1, "offer_range": max(base.offer_range, 1)}))
            h, sh = base.hidden, base.syn_hidden
            n = {"dop": h, "drive": sh, "offer": self.tk.offer_init().size, "look": self.tk.n_look, "range": (h + 1) * self.tk.n_rg}
            for m, z in n.items():
                self.off["tk_" + m] = (k, k + z)
                k += z
        self.Pt = k                                                      # superset theta size
        self.P = self.Pt + self.Q                                        # genome size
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
        if self.tk is not None:
            return np.concatenate([self._lift_tk(th), self.q0 if q is None else np.asarray(q, np.float64)])
        if th.size != self.Pb:
            raise ValueError(f"--game-gene init theta P {th.size} != base P {self.Pb} or genome P {self.P}")
        return np.concatenate([th] + [self.ext_init[m] for m in ("mi", "twocomp", "offer")]
                              + [self.q0 if q is None else np.asarray(q, np.float64)])

    def _tk_split(self, th):
        """A try-and-keep theta of any variant (with / without look, range) -> (blocks of the plain part, offer, look, range)."""
        s0 = G.spec_for(G.Cfg(**{**self.base.dict(), "look": 0, "offer_range": 0}))
        nl, nr, x = self.tk.n_look, self.base.hidden + 1, th.size - s0.P
        if x not in (0, nl, nr, nl + nr) and not (self.tk.n_rg == 6 and x in (6 * nr, nl + 6 * nr)):
            raise ValueError(f"--game-gene init theta P {th.size}: not a try-and-keep theta ({s0.P} [+{nl}] [+{nr}]) or genome P {self.P}")
        if self.tk.n_rg == 6 and x in (6 * nr, nl + 6 * nr):
            return s0.unpack(th)[:9], th[s0.P_base:s0.P], th[s0.P:s0.P + nl] if x > 6 * nr else self.tk.look_init(), th[-6 * nr:]
        look = th[s0.P:s0.P + nl] if x >= nl else self.tk.look_init()
        rng = th[-nr:] if x in (nr, nl + nr) else np.zeros(nr)
        if self.tk.n_rg == 6:                                # kind logits start at 0: equal shares
            w, b = np.zeros((nr - 1, 6)), np.zeros(6)
            w[:, 0], b[0] = rng[:-1], rng[-1]
            rng = np.concatenate([w.ravel(), b])
        return s0.unpack(th)[:9], th[s0.P_base:s0.P], look, rng

    def _lift_tk(self, th):
        (W1, b1, W2, b2, Vh, Vf, c1, V2, c2), off, look, rng = self._tk_split(th)
        B = [np.zeros(s) for s in self.sb.shapes[:self.sb.mi_idx]]
        e = self.sb.n_ops - 1                                            # position of the EDIT_SYN op logit (gate)
        n = np.r_[np.arange(e), e + 1, e + 2]                            # the tk game's outputs: ops, amount, count
        B[0][:], B[1][:], B[4][:], B[6][:] = W1[:-1], b1, Vh, c1
        B[2][:, n], B[3][n], B[3][-1] = W2, b2, IDLE["type"]
        B[5][[0, 1, 2, 5, 6]] = Vf[[0, 1, 2, 4, 5]]                      # w, corr, lag-1 corr, fan-out, is_u
        B[7][:, :3], B[8][:3], B[8][3] = V2, c2, IDLE["flip"]
        B[10][:] = IDLE["gate"]
        return np.concatenate([x.ravel() for x in B] + [self.ext_init[m] for m in ("mi", "twocomp", "offer")]
                              + [W1[-1], Vf[3], off, look, rng])

    def _extract_tk(self, genome, cfg):
        W1, b1, W2, b2, Vh, Vf, c1, V2, c2 = self.sb.unpack(np.asarray(genome[:self.Pb]))[:9]
        t = lambda m: genome[slice(*self.off["tk_" + m])]  # noqa: E731
        e = self.sb.n_ops - 1
        n = np.r_[np.arange(e), e + 1, e + 2]
        out = [W1, t("dop"), b1, W2[:, n], b2[n], Vh, Vf[:3], t("drive"), Vf[5:7], c1, V2[:, :3], c2[:3], t("offer")]
        out += [t("look")] * cfg.look + [t("range")] * (cfg.offer_range > 0)
        return np.concatenate([np.asarray(x).ravel() for x in out])

    def fresh(self, scale, seed):
        """Untrained genome: a random theta of the base game, lifted."""
        return self.lift(scale * (G.spec_for(self.base) if self.tk is not None else self.sb).init(seed))

    def active(self, genome):
        """Try-and-keep bases: bool mask of the genome numbers that the game this genome decodes to uses: the decoded policy, and
        every gene that can change that game when it alone changes. The rest is neither perturbed nor counted in P, and wakes up
        when a mutation turns on a game that uses it. Vector genes: only the numbers read (state channels in use)."""
        genome = np.asarray(genome, np.float64)
        vals = raw_decode(self.q(genome), self.reg)
        cfg = decode_vals(vals, self.base)
        m, ref, k = np.zeros(self.P, bool), _used(cfg, self.base), self.Pt
        m[self.extract(np.arange(self.P, dtype=np.float64), cfg)[0].astype(int)] = True
        for x in self.reg:
            if x.kind == "vec":
                if x.name == "nm_par" and cfg.nm_k:
                    u = G.nm_unpack(np.arange(x.n, dtype=np.float64), cfg.nm_k)
                    m[k + np.concatenate([np.ravel(z) for z in u.values()]).astype(int)] = True
                elif x.name == "cell_par" and cfg.cell_k:   # of Ain and U2 only row 0 is used
                    u = G.nm_unpack(np.arange(x.n, dtype=np.float64), cfg.cell_k)
                    m[k + np.concatenate([np.ravel(z[0] if n in ("Ain", "U2") else z) for n, z in u.items()]).astype(int)] = True
                elif x.name == "obs_proj" and cfg.obs_proj and vals["obs_proj_on"]:
                    m[k:k + x.n] = True
            else:
                lo, hi = x.choices[0], x.choices[-1]
                alt = (lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)) if x.kind == "real" else x.choices
                m[k:k + x.n] = any(_used(decode_vals({**vals, x.name: v}, self.base), self.base) != ref for v in alt if v != vals[x.name])
            k += x.n
        return m

    def p_active(self, genome):
        m = self.active(genome)
        return dict(policy=int(m[:self.Pt].sum()), genes=int(m[self.Pt:].sum()), total=int(m.sum()))

    def sigma_vec(self, sigma, gg_sigma, gf_sigma=None):
        """sigma for the policy, gg_sigma for discrete / real genes, gf_sigma (default sigma) for the
        evolved rule-function params."""
        gf = float(sigma if gf_sigma is None else gf_sigma)
        return np.concatenate([np.full(self.Pt, float(sigma))]
                              + [np.full(x.n, gf if x.kind == "vec" else float(gg_sigma)) for x in self.reg])

    def p_split(self):
        nf = sum(x.n for x in self.reg if x.kind == "vec")
        return dict(policy=self.Pt, game_switches=self.Q - nf, game_functions=nf, total=self.P)

    def extract(self, genome, cfg):
        """Theta of the decoded game (index selection from the superset; no new values)."""
        sub = G.spec_for(cfg)
        if cfg.offer_tk:
            th = self._extract_tk(np.asarray(genome), cfg)
            assert th.size == sub.P, (th.size, sub.P)
            return th, sub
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
    return {"genes": [(x.name, x.kind, list(x.choices)) for x in gs.reg], "Q": gs.Q, "P_theta_super": gs.Pt,
            "P_base": gs.Pb, "P_genome": gs.P, "P_split": gs.p_split(),
            **({"P_start_game": gs.p_active(gs.fresh(1.0, 0))} if gs.tk is not None else {}), "gg_sigma": a.gg_sigma,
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
    return (f" | gg top [{short(top)}] P {gs.p_active(es.parents[0]) if gs.tk is not None else gs.p_split()} (decoded policy P {sub}) | gg pop "
            + " ".join(dist) + " | gg " + " ; ".join(per))


def test_str(gs, th, cfgs, rts):
    return "game-gene TEST " + " ".join(
        f"size {c.H}: [{short(decode(gs.q(th), c))}] E/N {x['E'] / max(x['N'], 1):.2f} learn/fwd_dev "
        f"{x['learn'] / x['fwd_dev']:.3f}" for c, x in zip(cfgs, rts)) + f" | P genome {gs.P} (game q {gs.Q})"
