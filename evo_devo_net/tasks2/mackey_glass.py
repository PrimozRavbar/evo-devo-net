"""Mackey-Glass tau=17 series (standard params), as in Jaeger & Haas 2004.

dx/dt = beta x(t-tau) / (1 + x(t-tau)^n) - gamma x(t),  beta=0.2, gamma=0.1, n=10, tau=17.
Fixed integrator: classical RK4, dt=0.1 (tau = 170 steps exactly); the delayed term at RK4
half steps is the linear interpolation (mean) of the two neighbouring grid values.
Constant initial history x=1.2 on [-tau, 0]; a transient of 2000 time units is dropped.
Subsampled every 10 integration steps -> sample step 1 time unit.
Returned signal y = tanh(x - 1) (Jaeger 2004 squashing), range about [-0.55, 0.3].
"""
import numpy as np

try:
    import numba
    _jit = numba.njit(cache=False)
except Exception:  # pragma: no cover
    def _jit(f):
        return f

BETA, GAMMA, NEXP, TAU = 0.2, 0.1, 10.0, 17.0
DT, SUB, TRANSIENT = 0.1, 10, 2000
X0 = 1.2


@_jit
def _integrate(n_samples, tau_steps, sub, dt, x0, beta, gamma, nexp, n_drop):
    total = (n_samples + n_drop) * sub
    h = np.empty(total + tau_steps + 1)
    h[:tau_steps + 1] = x0                          # history on [-tau, 0]
    out = np.empty(n_samples)
    k = 0
    for i in range(tau_steps, tau_steps + total):
        x = h[i]
        d0 = h[i - tau_steps]
        d1 = h[i - tau_steps + 1]
        dm = 0.5 * (d0 + d1)
        f0 = beta * d0 / (1.0 + d0 ** nexp)
        fm = beta * dm / (1.0 + dm ** nexp)
        f1 = beta * d1 / (1.0 + d1 ** nexp)
        k1 = f0 - gamma * x
        k2 = fm - gamma * (x + 0.5 * dt * k1)
        k3 = fm - gamma * (x + 0.5 * dt * k2)
        k4 = f1 - gamma * (x + dt * k3)
        h[i + 1] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        j = i + 1 - tau_steps                       # integration steps done
        if j % sub == 0:
            s = j // sub - 1 - n_drop
            if s >= 0:
                out[s] = h[i + 1]
                k += 1
    return out


_CACHE = {}


def mackey_glass(n_samples, raw=False):
    """First n_samples (after the transient) of the fixed MG17 trajectory. Deterministic."""
    key = (n_samples, raw)
    if key not in _CACHE:
        x = _integrate(n_samples, int(round(TAU / DT)), SUB, DT, X0, BETA, GAMMA, NEXP,
                       TRANSIENT)
        _CACHE[key] = x if raw else np.tanh(x - 1.0)
    return _CACHE[key].copy()
