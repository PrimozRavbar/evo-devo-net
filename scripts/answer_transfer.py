"""Exploratory: a genome of the ANSWER HNs game, unchanged, on other tasks (VALIDATION only). argv: <checkpoint> <task> <clips> <lives> [shuffle]"""
import sys, time
sys.path[:0] = ['.']
import numpy as np
ck, t, n, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
from evo_devo_net.answer import es as S
z = np.load(ck) if ck != "hand" else dict(th=S.A.hand(), it=-1)
S.need(t)
t0, R = time.time(), [S.job((z["th"], t, 900 + s, n, 600, False, dict(max_ops=2e10, shuffle_d=len(sys.argv) > 5))) for s in range(L)]
m = lambda k: np.mean([r[k] for r in R])  # noqa: E731
print(f"{ck} it {z['it']} -> {t} clips {n} {'dopamine of the clip before' if len(sys.argv) > 5 else ''}: val {m('val'):.3f} each {np.round([r['val'] for r in R], 3)} N {m('N'):.0f} E {m('E'):.0f} voters {m('voters'):.0f} learn/fwd {m('learn'):.2f} clips {m('clips'):.0f} | {time.time() - t0:.0f}s", flush=True)
