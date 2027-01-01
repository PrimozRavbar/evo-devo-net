"""CONTROL: does the wiring that the genome grew matter? The same grown nets, as grown and with shuffled wiring, trained the same way (validation clips, same lives)."""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from evo_devo_net.rules import es as S  # noqa: E402

torch.set_num_threads(1)
S.POINTS, S.LR = [0, 5, 15, 50], 0.01
th = np.load(sys.argv[1])[sys.argv[2]]
for t in sys.argv[3].split(","):
    S.need(t)
    for c in ("", "shuffled"):
        R = [S.life(th, t, 900 + q, 300, 2e10, False, c) for q in range(3)]
        m = lambda k: np.mean([r[k] for r in R])  # noqa: E731
        print(f"{'CONTROL ' + c if c else 'as grown'} {t} {sys.argv[2]}: score {m('val'):.2f} at steps {[round(float(m(f'at{k}')), 2) for k in range(4)]} N {m('N'):.0f} E {m('E'):.0f} ops total {m('ops'):.1e} training {m('ops_train'):.1e}", flush=True)
