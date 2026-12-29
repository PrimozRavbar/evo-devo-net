"""One episode of a chaotic forecasting task (tasks2/chaos.py): develop on the teacher-forced signal, freeze, ridge readout, free run."""
import numpy as np

from evo_devo_net.tasks2 import chaos as H

DEV_TEST_SEED = 2031


def episode_chaos(theta, spec, cfg, ep_seed, test=False):
    from . import game as G
    net, t = G.Net(cfg, ep_seed), cfg.task
    s0 = H.score(net.frozen_batch()[0], net.N, t, True)["test"] if test else None
    net.develop(theta, spec, H.dev_stream(t, cfg.T_d, DEV_TEST_SEED if test else G.data_seeds(ep_seed)[0]),
                starts=np.arange(cfg.T_d) % H.EPISODE == 0)
    net.frozen_flag = True                                  # scoring: any write asserts
    make, fwd_step = net.frozen_batch()
    r, o = H.score(make, net.N, t, test), {}
    G._common_out(net, cfg, o)
    fs = fwd_step * r["steps"]
    o.update(ret_val=r["val"], score=r["val"], ret_test=r["test"], step0_ret_test=s0, alpha=r["alpha"], fwd_score=fs, clip_fwd=fs,
             fwd=o["fwd_dev"] + fs, readout=r["readout_flops"], fwd_step=fwd_step)
    return o
