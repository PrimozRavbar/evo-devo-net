"""devbptt_check: charlm development + export matches the frozen forward; rand CONTROL keeps counts;
a BPTT step on the masked net keeps the sparse mask."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
torch = pytest.importorskip("torch")
import devbptt_check as B  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, B.GENOME_THETA)), reason="genome file")
def test_charlm_develop_export_train():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        net, info = B.develop_charlm(16, 0, T_d=300)
    finally:
        os.chdir(cwd)
    assert info["N"] > 16 and info["coverage"] >= 1
    ex = B.D.export(net)
    assert ex["wu"].shape[1] == 65
    assert B.D.check_export(net, ex) < 1e-5
    rx = B.D.random_like(ex, 0)
    for k in ("fill", "G", "GI"):
        assert rx[k].sum() == ex[k].sum()
    core, out = B.build_models(ex, 65)
    assert not core.a.requires_grad
    ids = torch.as_tensor(np.random.default_rng(0).integers(0, 65, (2, 11)))
    z = out(B.run_rec(core, B.onehot_t(ids[:, :-1])))
    loss = torch.nn.functional.cross_entropy(z.reshape(-1, 65), ids[:, 1:].reshape(-1))
    loss.backward()
    assert torch.all(core.W.grad[core.fill == 0] == 0)
    assert torch.all(core.wu.grad[core.umask == 0] == 0)
    assert core.a.grad is None
