"""GSC VERSIONS: Google Speech Commands (tasks2/gsc.py) split by word into 5 separate 7-class tasks, --task seqcls --tasks gsc_g1,...
The 35 sorted words were split once, np.random.default_rng(20261229).permutation(35) cut in fives of 7 (written out below). Each group
has its own readout; its fit / val / TEST pools are GSC's own train / validation / testing splits restricted to its words, its
development stream only its own fit clips. Same features, same global standardisation. gsc_g5 is HELD OUT: train_devnet.py refuses it
in an ES score. Plain gsc contains the words of every group, gsc_g5 included."""
import types

import numpy as np

from . import gsc as GS

GROUPS = {
    "gsc_g1": ["cat", "go", "off", "on", "stop", "yes", "zero"],
    "gsc_g2": ["dog", "down", "eight", "left", "marvin", "right", "seven"],
    "gsc_g3": ["follow", "four", "happy", "learn", "nine", "two", "wow"],
    "gsc_g4": ["bed", "five", "house", "no", "sheila", "three", "up"],
    "gsc_g5": ["backward", "bird", "forward", "one", "six", "tree", "visual"],
}
HELD_OUT = ("gsc_g5",)
ALL_WORDS = sorted(w for g in GROUPS.values() for w in g)          # class index of gsc.py = position here


class _Rows:
    """Rows idx of X, read only when asked for."""
    def __init__(self, X, idx):
        self.X, self.idx, self.shape = X, idx, (len(idx),) + X.shape[1:]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.X[self.idx[i]]


def _make(name):
    cls = np.array([ALL_WORDS.index(w) for w in GROUPS[name]])
    lab = np.full(GS.NCLS, -1)
    lab[cls] = np.arange(len(cls))                          # class within the group; -1: another group's word
    d = {}

    def data5():
        if not d:
            assert not GS.WORDS or GS.WORDS == ALL_WORDS
            X, y, _, Xt, yt = GS.data5()
            ti = np.flatnonzero(lab[yt] >= 0)
            d["d"] = X, lab[y], None, _Rows(Xt, ti), lab[yt[ti]]
            d["p"] = tuple(p[d["d"][1][p] >= 0] for p in GS.pools())
        return d["d"]

    def pools():
        data5()
        return d["p"]

    def dev_stream(T, seed):
        X, n = data5()[0], T // GS.T_BINS + 1
        ii = np.sort(np.random.default_rng(seed).choice(pools()[0], n, replace=False))
        return GS.seqs(X[ii]).reshape(-1, GS.DIN)[:T]

    return types.SimpleNamespace(name=name, words=GROUPS[name], data5=data5, pools=pools, dev_stream=dev_stream, seqs=GS.seqs,
                                 T_BINS=GS.T_BINS, DIN=GS.DIN, NCLS=len(cls), N_FIT=GS.N_FIT, N_VAL=GS.N_VAL, N_TEST=None,
                                 GSC_SEED=GS.GSC_SEED)


_M = {}


def module(name):
    if name not in _M:
        _M[name] = _make(name)
    return _M[name]
