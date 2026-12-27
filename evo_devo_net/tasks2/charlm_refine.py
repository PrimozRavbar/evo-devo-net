"""--fit-refine S (train_devnet, task charlm; regime A, USER-approved 2026-12-27): ES fitness = val
accuracy of the developed net after a short BPTT refinement.

Per ES evaluation, after development (numpy, no grad, theta never touched here):
1. export the frozen net to torch (scripts/devppo_check.export / RecNet, incl. the --mi forward);
2. train recurrent weights on their fixed developed mask, input weights on their mask, biases and a
   linear readout n -> V by BPTT / Adam for S steps (seq, batch, lr fixed CLI values, no schedule,
   grad clip 1.0, state from 0 each batch, leak fixed), one-hot input in the charlm vocab permutation;
3. score: from state 0 on WASH + N_VAL chars of the VAL split (offset from the refine val seed),
   next-char accuracy / bpc on the last N_VAL. The test split is read only with test=True (final
   TEST line of train_devnet, never fitness or selection).
The refined weights live only inside this call and are discarded; nothing is fed back to the net or
theta. Seeds (refine_seeds) come from the episode seed only, so within an ES iteration every
candidate (both members of each antithetic pair included) gets the same training segments, the same
readout init and the same val segment; they change between iterations with the episode seed.
FLOPs (as scripts/devbptt_check): F = devppo fwd_flops + 2 n V + V per char; a training step =
3 F batch seq + 10 per trainable param (Adam); refine_fl = S steps; refine_eval_fl = F * eval chars."""
import os
import sys

import numpy as np

from . import charlm as CL

_SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts")
CLIP = 1.0


def _devppo():
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    import devppo_check as D
    return D


def refine_seeds(ep_seed):
    """(train-segment seed, torch init seed, val-segment seed) from the episode seed only."""
    r = np.random.default_rng([int(ep_seed) & ((1 << 62) - 1), 91]).integers(1 << 31, size=3)
    return int(r[0]), int(r[1]), int(r[2])


def _segment(split, n, seed):
    o = int(np.random.default_rng(seed).integers(0, len(split) - n - CL.WASH - 2))
    return split[o:o + CL.WASH + n + 1]


def refine_charlm(net, S, ep_seed, seq=100, batch=32, lr=2e-3, test=False):
    """BPTT-refine a copy of the frozen net (see module doc). Returns dict(refine_val, refine_bpc_val,
    refine_fl, refine_eval_fl, refine_F, refine_nparam [, refine_acc_test, refine_bpc_test])."""
    import torch
    torch.set_num_threads(1)
    D = _devppo()
    tr, va, _, V, _ = CL.data()
    ds, isd, vs = refine_seeds(ep_seed)
    ex = D.export(net)                                       # copies of the net's arrays
    RecNet = D.torch_modules()[0]
    torch.manual_seed(isd)
    core = RecNet(ex)
    core.a.requires_grad_(False)
    out = torch.nn.Linear(core.n, V)
    ps = [q for q in list(core.parameters()) + list(out.parameters()) if q.requires_grad]
    n = core.n
    F = D.fwd_flops(ex) + 2 * n * V + V
    nparam = int(core.fill.sum() + core.umask.sum()) + n + n * V + V
    oh = lambda ids: torch.as_tensor(CL.onehot(np.asarray(ids).ravel()).reshape(*np.shape(ids), V),  # noqa: E731
                                     dtype=torch.float32)

    def logits(ids):
        U = oh(ids)
        x = core.init_state(U.shape[0])
        hs = []
        for t in range(U.shape[1]):
            x = core(x, U[:, t])
            hs.append(core.xof(x))                  # readout reads x only (--twocomp)
        return out(torch.stack(hs, 1))

    opt = torch.optim.Adam(ps, lr=lr)
    st = np.random.default_rng(ds).integers(0, len(tr) - seq - 1, (S, batch))
    for s in range(S):
        x = torch.as_tensor(np.stack([tr[i:i + seq + 1] for i in st[s]]))
        z = logits(x[:, :-1])
        loss = torch.nn.functional.cross_entropy(z.reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, CLIP)
        opt.step()

    def score(seg):
        with torch.no_grad():
            z = logits(seg[None, :-1])[0, CL.WASH:].double().numpy()
        y = seg[1 + CL.WASH:]
        return float((z.argmax(1) == y).mean()), CL.softmax_ce(z, y), len(seg) - 1

    acc, bpc, L = score(_segment(va, CL.N_VAL, vs))
    res = dict(refine_val=acc, refine_bpc_val=bpc, refine_F=float(F), refine_nparam=nparam,
               refine_fl=float(S * (3 * F * batch * seq + 10 * nparam)), refine_eval_fl=float(F * L))
    if test:
        te = CL.data()[2]
        at, bt, Lt = score(_segment(te, CL.N_TEST, CL.CHARLM_SEED))
        res.update(refine_acc_test=at, refine_bpc_test=bt)
        res["refine_eval_fl"] += float(F * Lt)
    return res


def make_post(S, ep_seed, mix=0.0, seq=100, batch=32, lr=2e-3, test=False):
    """episode_charlm post hook: refine, then score = (1 - mix) refine_val + mix ridge val."""
    def post(net, out):
        r = refine_charlm(net, S, ep_seed, seq, batch, lr, test)
        out.update(r, ridge_val=out["acc_val"])
        out["score"] = r["refine_val"] if mix == 0 else (1 - mix) * r["refine_val"] + mix * out["acc_val"]
    return post
