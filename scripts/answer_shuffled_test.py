"""CHECK: TEST of a genome with the wrong dopamine (the clip before), on the TEST lives of run seed <run>. argv: <genome> <run> <task>..."""
import sys
import os; sys.path[:0] = [os.environ.get('CODE', '.')]
import numpy as np
from evo_devo_net.answer import es as S
th, run = np.load(sys.argv[1])["th"], int(sys.argv[2])
for t in sys.argv[3:]:
    S.need(t)
    r = [S.job((th, t, 10_000_000 + 1000 * run + s, 1500, 200, True, dict(max_ops=3e8, shuffle_d=True)))["test"] for s in range(10)]
    print(f"{sys.argv[1]} {t} wrong dopamine TEST {np.mean(r):.3f} each {np.round(r, 3).tolist()}", flush=True)
