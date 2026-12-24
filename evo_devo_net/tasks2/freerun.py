"""Free-run (closed-loop) prediction protocol on Mackey-Glass tau=17 (A-MG task harness).

Net interface: make_states_fn(B) -> step, a FRESH net with B independent copies (state zero);
step(u) takes the current input u (shape (B,)) and returns features X (B, N) after the update.
The net never sees anything but u, so in closed loop it receives its own prediction as input.
Readout yhat(t+1) = X(t) . w + b (ridge, intercept unpenalized), fit on the train segment.

Data layout on one fixed MG17 trajectory y (mackey_glass.mackey_glass), all disjoint:
  train   [0, TRAIN_WASH + TRAIN_LEN]: teacher forced, first TRAIN_WASH steps dropped, ridge on
          the next TRAIN_LEN (input y(t), target y(t+1)).
  val     N_VAL windows, then test N_TEST windows; each window = WARM teacher-forced steps +
          HORIZON closed-loop steps (+1 target), windows separated by GAP, no overlap with
          each other or with train.
In a window starting at s: inputs y(s..s+WARM-1) teacher forced; the output at the last warm
step is yhat(s+WARM) (closed-loop step k=1); from then on u = previous yhat (k = 2..HORIZON).

VPT (valid prediction time), fixed threshold THRESH = 0.4:
  e(k) = sqrt(mean_{j=1..k} (yhat_j - y_j)^2) / SD,   SD = std of y on the train targets
  (running, cumulative normalized RMSE); VPT = (first k with e(k) > 0.4) - 1, or HORIZON if
  it never crosses. Also reported: vpt_inst (instantaneous |err|/SD > 0.4, Pathak 2018 style).
Ridge alpha (relative: lambda = alpha * trace(Gram)/N) is chosen by mean val VPT from ALPHAS;
test windows are only used for the reported score.

Step-0 score (regime A): vpt_test of the net as given (developed, no weight training) with only
this ridge readout fitted on the train segment; any later trainer reports its own step counts.
Cost per evaluate_freerun call: ridge_flops (one eigendecomposition shared by all alphas:
primal 2*T*N^2 + 9*N^3, T = TRAIN_LEN) + forward steps (TRAIN_WASH + TRAIN_LEN + closed-loop
steps, val windows x len(ALPHAS) in one batch, early-stopped once every copy crossed).
"""
import time

import numpy as np

from .mackey_glass import mackey_glass

TRAIN_WASH, TRAIN_LEN = 500, 4000
WARM, HORIZON, GAP = 300, 4000, 100
N_VAL, N_TEST = 10, 20
THRESH = 0.4
ALPHAS = 10.0 ** np.arange(-14, -1, 1.0)
WIN = WARM + HORIZON + 1
VAL0 = TRAIN_WASH + TRAIN_LEN + 1 + GAP
TEST0 = VAL0 + N_VAL * (WIN + GAP)
T_TOTAL = TEST0 + N_TEST * (WIN + GAP)


def series():
    return mackey_glass(T_TOTAL)


def starts(split):
    if split == "val":
        return VAL0 + np.arange(N_VAL) * (WIN + GAP)
    return TEST0 + np.arange(N_TEST) * (WIN + GAP)


def ridge_weights(X, Y, alphas):
    """X: T x N, Y: T. Returns W (A x N), b (A,), flops of the fit (all alphas)."""
    T, N = X.shape
    mu, ym = X.mean(0), Y.mean()
    Xc, yc = X - mu, Y - ym
    if N <= T:
        G = Xc.T @ Xc
        e, Q = np.linalg.eigh(G)
        r = Q.T @ (Xc.T @ yc)
        fl = 2 * T * N * N + 9 * N ** 3 + 2 * T * N + 2 * N * N
        e = np.maximum(e, 0)
        lam0 = max(e.sum() / N, 1e-300)
        W = np.stack([Q @ (r / (e + a * lam0)) for a in alphas])
        fl += len(alphas) * 2 * N * N
    else:
        K = Xc @ Xc.T
        e, U = np.linalg.eigh(K)
        r = U.T @ yc
        XU = Xc.T @ U
        fl = 2 * T * T * N + 9 * T ** 3 + 2 * T * T + 2 * T * T * N
        e = np.maximum(e, 0)
        lam0 = max(e.sum() / N, 1e-300)
        W = np.stack([XU @ (r / (e + a * lam0)) for a in alphas])
        fl += len(alphas) * 2 * N * T
    b = ym - W @ mu
    return W, b, float(fl)


def _closed_loop(make_states_fn, y, st, W, b, sd, horizon=HORIZON, count=None):
    """Run all (start, readout) pairs in one batch. W: A x N. Returns vpt, vpt_inst (S x A)
    and one-step val NRMSE over the last 100 warm steps (S x A)."""
    S, A = len(st), len(W)
    B = S * A
    HZ = horizon
    step = make_states_fn(B)
    Wb = np.repeat(W[None], S, 0).reshape(B, -1)
    bb = np.tile(b, S)
    s_idx = np.repeat(st, A)
    se1 = np.zeros(B)
    for k in range(WARM):
        X = step(y[s_idx + k])
        if count is not None:
            count[0] += B
        if k >= WARM - 100:
            p = (X * Wb).sum(1) + bb
            se1 += (p - y[s_idx + k + 1]) ** 2
    nrmse1 = np.sqrt(se1 / 100) / sd
    yhat = (X * Wb).sum(1) + bb
    cum = np.zeros(B)
    vpt = np.full(B, HZ)
    vpt_i = np.full(B, HZ)
    alive = np.ones(B, bool)
    alive_i = np.ones(B, bool)
    for k in range(1, HZ + 1):
        yhat = np.nan_to_num(yhat, nan=1e3, posinf=1e3, neginf=-1e3)
        err2 = (yhat - y[s_idx + WARM + k - 1]) ** 2
        cum += err2
        cross = alive & (np.sqrt(cum / k) / sd > THRESH)
        vpt[cross] = k - 1
        alive &= ~cross
        cross_i = alive_i & (np.sqrt(err2) / sd > THRESH)
        vpt_i[cross_i] = k - 1
        alive_i &= ~cross_i
        if not alive.any() and not alive_i.any():
            break
        if k == HZ:
            break
        X = step(np.clip(yhat, -10, 10))
        if count is not None:
            count[0] += B
        yhat = (X * Wb).sum(1) + bb
    return vpt.reshape(S, A), vpt_i.reshape(S, A), nrmse1.reshape(S, A)


def evaluate_freerun(make_states_fn, alphas=ALPHAS, do_test=True, metric="run",
                     horizon=HORIZON, n_val=N_VAL, val_horizon=None):
    """Returns dict with val/test VPT stats, chosen alpha, ridge flops, timings.
    metric: 'run' (running RMS, CONTROL default) or 'inst' selects alpha by that val VPT.
    horizon: closed-loop horizon of val windows (val_horizon overrides) ; test always HORIZON.
    n_val: use the first n_val val windows. fwd_steps = net copy-steps run (cost)."""
    cnt = [0]
    vh = val_horizon or horizon
    t0 = time.time()
    y = series()
    step = make_states_fn(1)
    n = TRAIN_WASH + TRAIN_LEN
    Xs = []
    for t in range(n):
        X = step(y[t:t + 1])
        cnt[0] += 1
        if t >= TRAIN_WASH:
            Xs.append(X[0].copy())
    X = np.array(Xs)
    Y = y[TRAIN_WASH + 1:n + 1]
    sd = float(Y.std())
    t_train = time.time() - t0
    t1 = time.time()
    W, b, fl = ridge_weights(X, Y, alphas)
    nrmse_train = np.sqrt(((X @ W.T + b - Y[:, None]) ** 2).mean(0)) / sd
    t_ridge = time.time() - t1
    t1 = time.time()
    v, vi, n1 = _closed_loop(make_states_fn, y, starts("val")[:n_val], W, b, sd, vh, cnt)
    t_val = time.time() - t1
    vm = (vi if metric == "inst" else v).mean(0)
    ia = int(np.argmax(vm))
    out = dict(N=X.shape[1], alpha=float(alphas[ia]), vpt_val=float(v[:, ia].mean()),
               vpt_inst_val=float(vi[:, ia].mean()),
               vpt_val_sd=float(v[:, ia].std()), vpt_val_by_alpha=vm.tolist(), metric=metric,
               nrmse1_val=float(n1[:, ia].mean()), nrmse_train=float(nrmse_train[ia]),
               ridge_flops=fl, t_train=t_train, t_ridge=t_ridge, t_val=t_val)
    if do_test:
        t1 = time.time()
        vt, vti, n1t = _closed_loop(make_states_fn, y, starts("test"), W[ia:ia + 1],
                                    b[ia:ia + 1], sd, HORIZON, cnt)
        out.update(vpt_test=float(vt.mean()), vpt_test_sd=float(vt.std()),
                   vpt_test_all=vt[:, 0].tolist(), vpt_inst_test=float(vti.mean()),
                   vpt_inst_test_sd=float(vti.std()),
                   nrmse1_test=float(n1t.mean()), t_test=time.time() - t1)
    out["t_total"] = time.time() - t0
    out["fwd_steps"] = cnt[0]
    return out
