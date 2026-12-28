"""CONTROL (no learning): does a closed-loop net use its input at all? Same grown net and episodes, input zeroed; motor
trace statistics; and constant small thrusts (waterworld) as blind policies. Usage: python scripts/blind_check.py LOG [eps]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import closed_twins as T  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

log, eps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10


class Env:
    def __init__(self, task, blind=False, const=None):
        self.e, self.blind, self.const, self.Y = CLP.make(task, T.EVAL_SEED), blind, const, []

    def f(self, u):
        return u * 0 if self.blind else u

    def reset(self):
        return self.f(self.e.reset())

    def step(self, y):
        y = y if self.const is None else self.const
        self.Y.append(np.array(y))
        u, r, d = self.e.step(y)
        return self.f(u), r, d


net, n_out = T.twin(log, "grown", 0)
m, g = C.motor_groups(net, n_out)
print(f"BLIND {log}: motors {len(m)} | recurrent synapses into motors {int((net.src[m] < net.cap).sum())} | input synapses "
      f"into motors {int((net.wu[m] != 0).sum())}")
for blind in (False, True):
    env = Env(net.cfg.task, blind)
    r = C.live(net, env, 0, eps, n_out)[0]
    Y = np.array(env.Y)
    print(f"BLIND input {'ZEROED' if blind else 'normal'}: ret {np.mean(r):.3f} se {np.std(r) / len(r) ** .5:.3f} | motor out mean "
          f"{Y.mean(0).round(4)} sd over time {Y.std(0).round(4)}", flush=True)
if net.cfg.task == "waterworld":
    for v in ((0, 0), tuple(Y.mean(0)), (.02, 0), (.05, 0), (.05, .05), (.1, 0), (.1, .1)):
        env = Env("waterworld", const=np.array(v))
        r = []
        for _ in range(eps):
            env.reset()
            R, d = 0.0, False
            while not d:
                _, x, d = env.step(None)
                R += x
            r.append(R)
        print(f"BLIND constant thrust {np.round(v, 4)}: ret {np.mean(r):.3f} se {np.std(r) / len(r) ** .5:.3f}", flush=True)
