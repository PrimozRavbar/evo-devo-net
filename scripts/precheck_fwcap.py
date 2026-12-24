"""FW-CAP pre-checks on Autoencode-L (info only, never gate):
 (1) hand-written policies in game ops vs the frozen net (plasticity off), test stream + 4 seeds;
 (2) CONTROL-free random search: R random policies (spec.init) vs the frozen net on 2 seeds.
  PYTHONPATH=. python scripts/precheck_fwcap.py --L 4 --R 192 --log runs/fwcap/precheck_L4.log"""
import argparse

import numpy as np

from evo_devo_net.fwcap import game as F


def hand(name):
    sp = F.Spec()
    th = np.zeros(sp.P)
    g = th[:F.N_GF]
    v = th[F.N_GF + 1:F.N_GF + 1 + F.N_SF]
    if name == "hebb_dopa":          # fire when D > 0 and post active; dw = +eta * pre trace
        g[0], g[2], th[F.N_GF] = 3.0, 6.0, -5.0
        v[1] = 0.3
    elif name == "antihebb_dopa":    # fire when D < 0 and post active; dw = -eta * pre trace
        g[0], g[2], th[F.N_GF] = 3.0, -6.0, -5.0
        v[1] = -0.3
    elif name == "decay_on_error":   # fire on |D|, shrink weights toward 0 when D < 0
        g[2], g[3], th[F.N_GF] = -3.0, 3.0, -5.0
        v[3] = -0.2
    th[-2] = 1.0                      # trace lam = sigmoid(1) ~ 0.73
    th[-1] = 0.0                      # leak a = 0.5
    return th


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--n-eps", type=int, default=30)
    p.add_argument("--R", type=int, default=192)
    p.add_argument("--log", default="")
    a = p.parse_args()
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    cfg = F.Cfg(L=a.L, n_eps=a.n_eps)
    sp = F.Spec()
    seeds = [101, 102, 103, 104]
    fz = [F.episode(sp.init(0), sp, cfg, s, plastic=False)["score"] for s in seeds]
    fzt = F.episode(sp.init(0), sp, cfg, 0, test=True, plastic=False)
    log(f"precheck FW-CAP L {a.L} n_eps {a.n_eps} cfg {cfg.dict()} | frozen net reward seeds "
        f"{np.round(fz, 4).tolist()} mean {np.mean(fz):+.4f} test {fzt['score']:+.4f} acc "
        f"{fzt['acc']:.4f}")
    for nm in ("hebb_dopa", "antihebb_dopa", "decay_on_error"):
        th = hand(nm)
        rs = [F.episode(th, sp, cfg, s) for s in seeds]
        rt = F.episode(th, sp, cfg, 0, test=True)
        log(f"hand {nm}: reward seeds {np.round([r['score'] for r in rs], 4).tolist()} mean "
            f"{np.mean([r['score'] for r in rs]):+.4f} (frozen {np.mean(fz):+.4f}) test "
            f"{rt['score']:+.4f} acc {rt['acc']:.4f} first/last {rt['rew_first']:+.3f}/"
            f"{rt['rew_last']:+.3f} learn/fwd {rt['learn'] / rt['fwd']:.3f} fire {rt['fire']:.4f} writes {rt['writes']} fail {rt['fail']}")
    sc = np.array([[F.episode(sp.init(j), sp, cfg, s)["score"] for s in seeds[:2]]
                   for j in range(a.R)])
    m = sc.mean(1)
    lf = [F.episode(sp.init(j), sp, cfg, seeds[0]) for j in range(8)]
    log(f"random policies learn/fwd (first 8, seed 0): "
        f"{np.round([r['learn'] / r['fwd'] for r in lf], 3).tolist()}")
    f2 = np.mean(fz[:2])
    log(f"random {a.R} policies (2 seeds): mean {m.mean():+.4f} median {np.median(m):+.4f} max "
        f"{m.max():+.4f} min {m.min():+.4f} | frozen (same 2 seeds) {f2:+.4f} | frac > frozen "
        f"{(m > f2).mean():.3f} frac >= frozen + 0.1 {(m >= f2 + 0.1).mean():.3f} | best j "
        f"{int(m.argmax())}")


if __name__ == "__main__":
    main()
