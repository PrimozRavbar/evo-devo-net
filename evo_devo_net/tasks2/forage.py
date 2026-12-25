"""Food/poison foraging (numpy port of the old multi-patch world, evo_devo_net/scale/world.py) as a
regime-A closed-loop task (--task forage).

World (fixed, as world.py with worth_odd on): PN moving Gaussian odor patches (sigma PATCH_SIGMA,
drift PATCH_SPEED per step, bouncing off the walls of the unit square); patch j carries odor
features f_j in [0, 1]^F; its worth v_j = tanh(gain * (teacher(f_j, cue) - mid(cue)) / scale) with a
fixed random teacher MLP (seed TEACHER_SEED) made odd in the cue (flipping the cue flips every
worth), centred per cue state (about half the patches are food under every cue). The cue (C bits,
+-1) is drawn once per trial. Value of a point = sum_j v_j conc_j. Sensors (the net's input
channels, din = R*F + F + C = 38): for each of R ring positions (radius SENSOR_RADIUS) and odor
channel, tanh(CONTRAST_GAIN * (x - ring mean) / (ring mean + ODOR_EPS)); per channel the log level
tanh((log(ring mean + 1e-4) + 4) / 4); then the cue bits. The body does not turn.
Trial: T_TRIAL = 100 steps from a uniform random start; per step the animal moves by
v = STEP * y / max(1, |y|) (y = 2-d controller output; speed clipped to STEP), position clipped to
[0, 1], then the patches drift. Trial score (world.py): mean over steps of value(a_t) - value(a_0)
at the current patch positions (gain over standing still).
Teacher signal (only to fit the readout, never a net input): the soft-normalised value gradient at
the animal, g / sqrt(|g|^2 + G_EPS^2) (2-d, |.| < 1).
Pipeline (any recurrent state machine given as make_step(B) -> step(u (B, din)) -> x (B, n),
B copies from x = 0, i.e. reset per trial):
  1) fit trials (N_FIT) and alpha-selection trials (N_VALX) driven by the fixed exploration
     controller d = ghat + EXPLORE_NOISE * xi (xi ~ N(0, I_2), clipped speed): states on-distribution;
  2) ridge (centred, intercept, lambda = alpha * trace(gram)/N) from the state at every step to ghat
     at that step; alpha from ALPHAS by valx MSE (fit-only model); r2_val = R^2 of that model on valx;
  3) CLOSED LOOP: N_VAL fresh trials, the animal moves by the readout; score = mean trial score
     (ES fitness). test: refit on fit+valx with the chosen alpha, N_TEST closed-loop trials from the
     fixed seed FORAGE_SEED.
Reference controllers on the same trials: teacher (v = STEP * ghat, upper bound) and blind
(cue-free: climbs the summed odor contrast, approaches food and poison alike).
mode "poison" (simpler, the old env.py poison mode; known-solvable calibration case): 2 patches,
2 odors, patch A smells only of odor 0 and B only of odor 1; one cue bit: worth A = cue, B = -cue
(din = 2R + 2 + 1 = 19). Same dynamics, sensors, teacher and pipeline.
"""
import math

import numpy as np

from .reservoir import Flops, _basis

PN, F, C, R = 4, 4, 2, 8
TEACHER_HIDDEN, TEACHER_SEED, WORTH_GAIN = 16, 0, 2.0
PATCH_SIGMA, PATCH_SPEED = 0.15, 0.004
SENSOR_RADIUS, CONTRAST_GAIN, ODOR_EPS = 0.02, 10.0, 1e-3
T_TRIAL, STEP = 100, 0.02
G_EPS = 0.02
EXPLORE_NOISE = 0.6
ALPHAS = 10.0 ** np.arange(-8, 3)
N_FIT, N_VALX, N_VAL, N_TEST = 200, 50, 50, 200
FORAGE_SEED = 6161                       # fixed data seed of the reported TEST
DIN = R * F + F + C
RING = np.stack([np.cos(2 * np.pi * np.arange(R) / R), np.sin(2 * np.pi * np.arange(R) / R)], -1)


MODES = {"multi": (PN, F, C), "poison": (2, 2, 1)}


def dims(mode="multi"):
    """(patches, odors, cue bits, din) of a mode."""
    pn, f, c = MODES[mode]
    return pn, f, c, R * f + f + c


def input_dim(mode="multi"):
    return dims(mode)[3]


class Teacher:
    """Fixed random worth function (numpy port of MultiPatchWorld's teacher, worth_odd on)."""

    def __init__(self, seed=TEACHER_SEED):
        g = np.random.default_rng([seed, 808])
        self.W1 = g.standard_normal((F + C, TEACHER_HIDDEN)) * 2.0 / math.sqrt(F + C)
        self.b1 = g.standard_normal(TEACHER_HIDDEN) * 0.5
        self.W2 = g.standard_normal(TEACHER_HIDDEN) / math.sqrt(TEACHER_HIDDEN)
        f = g.random((20000, F))
        cue = np.where(g.random((20000, C)) < 0.5, -1.0, 1.0)
        u = self._u(f, cue)
        idx = self._ci(cue)
        self.mid = np.array([np.median(u[idx == k]) for k in range(2 ** C)])
        self.scale = max(float((u - self.mid[idx]).std()), 1e-6)

    @staticmethod
    def _ci(cue):
        return ((cue > 0).astype(np.int64) * (2 ** np.arange(C))).sum(-1)

    def _raw(self, f, cue):
        return np.tanh(np.concatenate([2 * f - 1, cue], -1) @ self.W1 + self.b1) @ self.W2

    def _u(self, f, cue):
        return 0.5 * (self._raw(f, cue) - self._raw(f, -cue))   # odd in the cue

    def worth(self, f, cue):
        return np.tanh(WORTH_GAIN * (self._u(f, cue) - self.mid[self._ci(cue)]) / self.scale)


_TEACHER = []


def teacher():
    if not _TEACHER:
        _TEACHER.append(Teacher())
    return _TEACHER[0]


class Trials:
    """B independent trials (numpy state)."""

    def __init__(self, B, seed, stream, mode="multi"):
        self.mode = mode
        pn, nf, nc, _ = dims(mode)
        self.PN = pn
        g = np.random.default_rng([int(seed) & ((1 << 62) - 1), 6262, int(stream)]
                                  + ([] if mode == "multi" else [7]))
        self.g = g
        self.c = g.random((B, pn, 2))
        ang = 2 * np.pi * g.random((B, pn))
        self.v = PATCH_SPEED * np.stack([np.cos(ang), np.sin(ang)], -1)
        if mode == "multi":
            self.f = g.random((B, pn, nf))
            self.cue = np.where(g.random((B, nc)) < 0.5, -1.0, 1.0)
            self.w = teacher().worth(self.f, np.broadcast_to(self.cue[:, None, :], (B, pn, nc)))
        else:                                                           # poison: A odor 0, B odor 1
            self.f = np.broadcast_to(np.eye(2), (B, 2, 2)).copy()
            self.cue = np.where(g.random((B, 1)) < 0.5, -1.0, 1.0)
            self.w = np.concatenate([self.cue, -self.cue], 1)
        self.a = g.random((B, 2))
        self.a0 = self.a.copy()
        self.xi = g.standard_normal((T_TRIAL, B, 2))     # exploration noise (used only by explore)
        self.gain = np.zeros(B)
        self.t = 0

    def conc(self, p):
        """p (B, ..., 2) -> (B, ..., PN)."""
        sh = (p.shape[0],) + (1,) * (p.ndim - 2) + (self.PN, 2)
        d2 = ((p[..., None, :] - self.c.reshape(sh)) ** 2).sum(-1)
        return np.exp(-d2 / (2 * PATCH_SIGMA ** 2))

    def value(self, p):
        return (self.conc(p) * self.w).sum(-1)

    def ghat(self):
        k = self.conc(self.a) * self.w                                  # (B, PN)
        gr = (k[..., None] * (self.c - self.a[:, None, :])).sum(1) / PATCH_SIGMA ** 2
        return gr / np.sqrt((gr ** 2).sum(-1, keepdims=True) + G_EPS ** 2)

    def sense(self):
        p = self.a[:, None, :] + SENSOR_RADIUS * RING[None]             # (B, R, 2)
        x = np.einsum("brp,bpf->brf", self.conc(p), self.f)            # (B, R, F)
        m = x.mean(1, keepdims=True)
        contrast = np.tanh(CONTRAST_GAIN * (x - m) / (m + ODOR_EPS))
        level = np.tanh((np.log(m[:, 0] + 1e-4) + 4) / 4)
        return np.concatenate([contrast.reshape(len(x), -1), level, self.cue], -1)

    def move(self, y):
        """Animal moves by the controller output y (B, 2) (speed clipped), then the patches drift;
        accumulates value(a) - value(a0)."""
        n = np.sqrt((y ** 2).sum(-1, keepdims=True))
        self.a = np.clip(self.a + STEP * y / np.maximum(1.0, n), 0.0, 1.0)
        c = self.c + self.v
        out = (c < 0) | (c > 1)
        self.v = np.where(out, -self.v, self.v)
        self.c = np.where(c < 0, -c, np.where(c > 1, 2 - c, c))
        self.gain += self.value(self.a) - self.value(self.a0)
        self.t += 1

    def score(self):
        return self.gain / max(self.t, 1)


def explore_action(tr):
    return tr.ghat() + EXPLORE_NOISE * tr.xi[tr.t]


def blind_action(u, nf=F):
    """Cue-free controller: steer up the summed odor contrast (food and poison alike)."""
    con = u[:, :R * nf].reshape(len(u), R, nf).sum(-1)                 # (B, R)
    d = con @ RING
    return 3.0 * d


def run_open(make_step, B, seed, stream, controller=explore_action, mode="multi"):
    """Trials driven by a net-independent controller. Returns X (B*T, n) states (None if
    make_step is None), U (B, T, din) sensors, Y (B*T, 2) targets, scores (B,)."""
    tr = Trials(B, seed, stream, mode)
    step = make_step(B) if make_step is not None else None
    Xs, Us, Ys = [], [], []
    for _ in range(T_TRIAL):
        u = tr.sense()
        Us.append(u)
        Ys.append(tr.ghat())
        if step is not None:
            Xs.append(np.array(step(u), np.float64))
        tr.move(controller(tr))
    X = None if step is None else np.stack(Xs, 1).reshape(B * T_TRIAL, -1)
    return X, np.stack(Us, 1), np.stack(Ys, 1).reshape(B * T_TRIAL, 2), tr.score()


def run_closed(make_step, readout, B, seed, stream, mode="multi"):
    """Closed loop: the animal moves by readout(state). Returns (scores (B,), r2 of readout vs
    ghat on the visited states)."""
    tr = Trials(B, seed, stream, mode)
    step = make_step(B)
    P, Y = [], []
    for _ in range(T_TRIAL):
        u = tr.sense()
        y = readout(np.asarray(step(u), np.float64))
        P.append(y)
        Y.append(tr.ghat())
        tr.move(y)
    return tr.score(), r2(np.concatenate(P), np.concatenate(Y))


def run_policy(B, seed, stream, kind, mode="multi"):
    """Reference controllers: 'teacher' (STEP * ghat) or 'blind'."""
    tr = Trials(B, seed, stream, mode)
    for _ in range(T_TRIAL):
        u = tr.sense()
        tr.move(tr.ghat() if kind == "teacher" else blind_action(u, tr.f.shape[-1]))
    return tr.score()


def r2(P, Y):
    return float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def dev_stream(Td, seed, with_starts=False, mode="multi"):
    """Development input: Td steps of concatenated exploration-driven trials (own seed)."""
    n = Td // T_TRIAL + 1
    _, U, _, _ = run_open(None, n, seed, 99, mode=mode)
    U = U.reshape(-1, U.shape[-1])[:Td]
    st = np.zeros((n, T_TRIAL), bool)
    st[:, 0] = True
    st = st.reshape(-1)[:Td]
    return (U, st) if with_starts else U


def _fit(X, Y, fl):
    e, proj, coef, lam0 = _basis(X, fl)
    ym = Y.mean(0)
    Cf = coef(Y - ym)
    return e, proj, Cf, lam0, ym


def evaluate_forage(make_step, seed=FORAGE_SEED, test=True, fit_alpha=0.0, mode="multi"):
    """make_step(B) -> step(u (B, din)) -> x (B, n) (B copies from x = 0). Returns dict(score_val,
    [score_test], r2_val, r2_cl_val, alpha, teacher_val, blind_val, [teacher_test, blind_test],
    readout_flops, T = net copy-steps run). fit_alpha > 0: ES fitness uses that fixed alpha
    (no selection) - TEST always selects."""
    fl = Flops()
    Xf, _, Yf, _ = run_open(make_step, N_FIT, seed, 1, mode=mode)
    Xv, _, Yv, _ = run_open(make_step, N_VALX, seed, 2, mode=mode)
    n = Xf.shape[1]
    e, proj, Cf, lam0, ym = _fit(Xf, Yf, fl)
    Z = proj(Xv)
    best = (np.inf, 0, None)
    grid = [fit_alpha] if (fit_alpha > 0 and not test) else list(ALPHAS)
    for al in grid:
        Pv = Z @ (Cf / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Z) * len(e) * 2)
        err = float(((Pv - Yv) ** 2).mean())
        if err < best[0]:
            best = (err, al, Pv)
    al = best[1]
    out = dict(alpha=float(al), r2_val=r2(best[2], Yv), N=n)

    def make_readout(e, proj, Cf, lam0, ym):
        """Fold the eigenbasis into one direct (n, 2) weight + bias (counted once)."""
        Wt = Cf / (e + al * lam0)[:, None]
        p0 = proj(np.zeros((1, n)))
        Wd = (proj(np.eye(n)) - p0) @ Wt
        bd = (p0 @ Wt)[0] + ym
        fl.add(2 * n * len(e) * 2)

        def ro(x):
            fl.add(4 * len(x) * n)
            return x @ Wd + bd
        return ro

    # closed-loop readout on val = the fit-only model
    ro_val = make_readout(e, proj, Cf, lam0, ym)
    sv, r2cl = run_closed(make_step, ro_val, N_VAL, seed, 3, mode)
    out.update(score_val=float(sv.mean()), r2_cl_val=r2cl,
               teacher_val=float(run_policy(N_VAL, seed, 3, "teacher", mode).mean()),
               blind_val=float(run_policy(N_VAL, seed, 3, "blind", mode).mean()))
    T = (N_FIT + N_VALX + N_VAL) * T_TRIAL
    if test:
        e2, proj2, C2, lam2, ym2 = _fit(np.concatenate([Xf, Xv]), np.concatenate([Yf, Yv]), fl)
        st, r2t = run_closed(make_step, make_readout(e2, proj2, C2, lam2, ym2), N_TEST, seed, 4, mode)
        out.update(score_test=float(st.mean()), score_test_sd=float(st.std()), r2_cl_test=r2t,
                   teacher_test=float(run_policy(N_TEST, seed, 4, "teacher", mode).mean()),
                   blind_test=float(run_policy(N_TEST, seed, 4, "blind", mode).mean()))
        T += N_TEST * T_TRIAL
    out["readout_flops"] = fl.n
    out["T"] = T
    return out
