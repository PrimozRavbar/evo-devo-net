"""--io-tag D: fixed public I/O tags (game rule, no learning).

Every sensor HN and every motor HN carries a constant tag of D dims built mechanically from the task's obs/action
spec: tag = [one-hot quantity type (n_types), code (D - n_types)] / sqrt(2), code = unit-norm N(0, 1) vector drawn from
rng [IO_TAG_SEED, namespace, index] (namespace 0 = joint, 1 = body; index = MuJoCo joint / body id of that obs dim or
actuator). Same scheme for every task; seeded constant, not an ES param, not from data. All tags have norm 1; no
sensor is singled out. Hidden HNs (and every child, whatever its cell) have tag 0.
  humanoid (Humanoid-v5, 348 obs): types qpos, qvel, cinert, cvel, qfrc, cfrc, motor. qpos[2:] -> joint of that qpos
    address; qvel / qfrc_actuator[6:] -> joint of that dof; cinert / cvel / cfrc_ext [1:] -> body; motor -> actuator's joint.
  cheetah (HalfCheetah, 17 obs): types qpos, qvel, motor. qpos[1:] -> joint; qvel -> joint of that dof; motor -> joint.
"""
from __future__ import annotations

import numpy as np

IO_TAG_SEED = 20261224
NS_JOINT, NS_BODY = 0, 1
_CACHE = {}


def _spec(env: str):
    """[(type, namespace, index)] per obs dim and per action, from the MuJoCo model (mechanical)."""
    if env == "humanoid":
        from .humanoid import _make
        m = _make().model
        types = ["qpos", "qvel", "cinert", "cvel", "qfrc", "cfrc", "motor"]
        qj = [int(np.searchsorted(m.jnt_qposadr, a, side="right") - 1) for a in range(m.nq)]
        nb = m.nbody
        obs = [(0, NS_JOINT, qj[a]) for a in range(2, m.nq)]
        obs += [(1, NS_JOINT, int(m.dof_jntid[v])) for v in range(m.nv)]
        obs += [(2, NS_BODY, b) for b in range(1, nb) for _ in range(10)]
        obs += [(3, NS_BODY, b) for b in range(1, nb) for _ in range(6)]
        obs += [(4, NS_JOINT, int(m.dof_jntid[v])) for v in range(6, m.nv)]
        obs += [(5, NS_BODY, b) for b in range(1, nb) for _ in range(6)]
        act = [(6, NS_JOINT, int(m.actuator_trnid[k, 0])) for k in range(m.nu)]
        assert len(obs) == 348 and len(act) == 17, (len(obs), len(act))
    elif env == "cheetah":
        from .body import model
        m = model()
        types = ["qpos", "qvel", "motor"]
        qj = [int(np.searchsorted(m.jnt_qposadr, a, side="right") - 1) for a in range(m.nq)]
        obs = [(0, NS_JOINT, qj[a]) for a in range(1, m.nq)]
        obs += [(1, NS_JOINT, int(m.dof_jntid[v])) for v in range(m.nv)]
        act = [(2, NS_JOINT, int(m.actuator_trnid[k, 0])) for k in range(m.nu)]
        assert len(obs) == 17 and len(act) == 6, (len(obs), len(act))
    else:
        raise AssertionError("io_tag: cheetah / humanoid only")
    return types, obs, act


def tag_table(env: str, D: int):
    """(sensor tags (n_obs, D), motor tags (n_act, D), summary dict). Cached per (env, D)."""
    if (env, D) in _CACHE:
        return _CACHE[(env, D)]
    types, obs, act = _spec(env)
    nt = len(types)
    assert D > nt, f"io_tag: D must exceed the {nt} quantity types of {env}"
    dc = D - nt

    def tag(e):
        t, ns, idx = e
        v = np.zeros(D)
        v[t] = 1.0
        c = np.random.default_rng([IO_TAG_SEED, ns, idx]).standard_normal(dc)
        v[nt:] = c / np.linalg.norm(c)
        return v / np.sqrt(2.0)

    st = np.array([tag(e) for e in obs])
    mt = np.array([tag(e) for e in act])
    allt = np.vstack([st, mt])
    keys = {(e[1], e[2]) for e in obs + act}
    nrm = np.linalg.norm(allt, axis=1)
    summ = dict(D=D, n_types=nt, code_dims=dc, types=types, seed=IO_TAG_SEED,
                count_per_type={types[t]: sum(1 for e in obs + act if e[0] == t) for t in range(nt)},
                n_codes=len(keys), n_joint_codes=sum(1 for k in keys if k[0] == NS_JOINT),
                n_body_codes=sum(1 for k in keys if k[0] == NS_BODY),
                distinct_tags=int(np.unique(np.round(allt, 12), axis=0).shape[0]),
                norm_min=float(nrm.min()), norm_max=float(nrm.max()),
                rule="tag = [onehot(type), unit N(0,1) code from rng [seed, ns, id]] / sqrt(2); ns 0 joint, 1 body; "
                     "hidden HNs and all children tag 0; constant, not an ES param")
    _CACHE[(env, D)] = (st, mt, summ)
    return _CACHE[(env, D)]


def attach(net, env: str, D: int):
    """net.iotag (C, D): tags of the fixed seed sensor / motor cells; every other cell 0."""
    st, mt, _ = tag_table(env, D)
    assert net.sensors.size == st.shape[0] and net.motors.size == mt.shape[0], "io_tag: I/O count mismatch"
    tg = np.zeros((net.C, D))
    tg[net.sensors] = st
    tg[net.motors] = mt
    net.iotag = tg
    net.iotag_cells = np.concatenate([net.sensors, net.motors])
    return net


def check_no_child_tag(net):
    """Tags only on the seed I/O cells (I/O HNs never die, so no child is ever born there)."""
    nz = np.flatnonzero(np.abs(net.iotag).sum(1) > 0)
    assert np.array_equal(np.sort(nz), np.sort(net.iotag_cells)), "io_tag: tag outside the seed I/O cells"
    assert np.isin(net.role[nz], (0, 1)).all(), "io_tag: tagged cell not a live sensor / motor"


def check_newborn(net, nb):
    """Newborn cells (children) never carry a tag."""
    assert not net.iotag[nb].any(), "io_tag: a child carries a tag"
