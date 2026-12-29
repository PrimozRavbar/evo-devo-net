"""--task xtask (--xtasks shd,gsc,waterworld,fourrooms,breakout,freeway): ONE genome, one cross-task ES
fitness (USER 2026-12-28). Per member t: s_t = (score_t - RAND_t) / (BP_t - RAND_t); fitness = mean of s_t over
the members evaluated (all, or --xt-k of them drawn from the episode seed: identical for every candidate of an
iteration, so antithetic pairs and re-scored parents see the same subset). TEST scores every member.
Members: seqcls (dev net + ridge on [final, mean] state; devnet/game.episode_seqcls, one member) and closed
loop (design C: motor HNs = actions, no trained head; devnet/closed.episode_closed).
REFS are FIXED before launch (logged in the config line); every number below is read from a CONTROL log:
  shd / gsc (val, ES protocol --sq-fit 600 --sq-val 300): tasks2/seqcls.REFS (RAND = random ESN N256 best config
    val acc on the same subset, BP = GRU H128 BPTT fm 15 min frozen + ridge), runs/shd_ctl/sub_{shd,gsc}_*.log;
    TEST: tasks2/seqcls.REFS_TEST (runs/shd_ctl/esn256_grid2.log, gru128_fm_lr3e-3.log, gsc_esn256.log,
    gsc_gru128_fm.log).
  Closed-loop RAND = best trivial policy (best constant action or uniform random; scripts/const_policy_refs.py ->
    runs/explore_gap/const_policy_refs.log), so s > 0 needs behaviour that depends on the input. s > 0 does NOT mean
    "beats a random net": RANDNET below (random ESN + PPO-trained head) is reported next to every TEST.
  waterworld: RAND = zero thrust +21.34 (64 eps; uniform random -143.3), BP = PPO GRU64 60 min ret50 +145.63 (runs/explore_gap/waterworld_gru64_60min_s0.log).
  fourrooms: RAND = random policy 0.0490 (runs/explore_gap/closed_refs_fourrooms.log, same encoding / closed
    TEST seed), BP = PPO GRU64 15 min ret50 0.5958 (runs/explore_gap/fourrooms_gru64_s0.log).
  breakout / freeway: RAND = uniform random 0.545 (200 eps; best constant 0.525) / constant action 2 (up) 17.33
    (24 eps; uniform random 0.17), BP = PPO CNN 10 min ret100 8.76 / 61.00 (runs/gapcheck/minatar_*_cnn.log).
  crafter: NOT a member (2026-12-28 audit): a random ESN256 + PPO head reaches ret50 3.66 >= PPO GRU64 3.64
    (runs/explore_gap/crafter_{esn256,gru64}_s0.log), so it fails the task gate. Still playable as --task crafter.
IO (fixed I/O layout game rules, not genes): in_C per member = channels of one input group (shd/gsc 5 as the
seqcls screens, waterworld 13, fourrooms 10 = one view cell, breakout 4 / freeway 7 = one pixel); the
genome's in_C gene is not used in xtask. Closed members: n_seed_out N_SEED_OUT motor seeds, out_cols 1, input
columns clamped to W - out_cols - 1 (as gamegene.fix for closed tasks), NVAL scored episodes in the ES fitness."""
import numpy as np

from . import chaos as CH
from . import loco as LO
from . import seqcls as SQ

# Locomotion refs (RAND, BP), mean return over forward / backward pairs at --loco-len 300. None = not measured: FILL IN BEFORE LAUNCH;
# a run with an unset member is refused. Standing still and input-blind nets score 0 by construction.
LOCO_REFS = {
    "cheetah_fb": None, "cheetah_fb_pos": None, "cheetah_fb_body": None, "walker_fb": None,
    "cheetah_fb_newbody": None, "ant_fb": None, "hopper_fb": None,          # held out: never in an ES score
}
HELD_OUT = LO.HELD_OUT + SQ.HELD_OUT + CH.HELD_OUT
REFS = {                                 # (RAND, BP) of the ES fitness (val)
    "shd": (0.4203, 0.6910),
    "gsc": (0.2993, 0.8327),
    "waterworld": (21.3386, 145.63),
    "fourrooms": (0.0490, 0.5958),
    "breakout": (0.5450, 8.76),
    "freeway": (17.3333, 61.00),
    **{g: SQ.REFS.get(g) for g in SQ.GROUPS}, **LOCO_REFS, **{t: None for t in CH.TASKS},       # chaos: --xt-rank only
}
REFS_TEST = {**REFS, "shd": (0.6170, 0.8057), "gsc": (0.6009, 0.8871), **{g: SQ.REFS_TEST.get(g) for g in SQ.GROUPS}}
RANDNET = {                              # CONTROL, TEST line only: best random net + trained head / ridge (max over N)
    "shd": 0.697, "gsc": 0.736,          # ESN N1024 + ridge (runs/shd_ctl)
    "waterworld": -25.44, "fourrooms": 0.4958, "breakout": 5.37, "freeway": 28.10,   # ESN / rand net + PPO head
}
SEQCLS = ("shd", "gsc") + tuple(SQ.GROUPS)
IN_C = {"shd": 5, "gsc": 5, "waterworld": 13, "fourrooms": 10, "breakout": 4, "freeway": 7,
        **{g: 5 for g in SQ.GROUPS}, **{t: v["din"] for t, v in LO.TASKS.items()}, **{t: 5 for t in CH.TASKS}}      # locomotion: every input HN gets every sensor
NVAL = {"waterworld": 2, "fourrooms": 10, "breakout": 5, "freeway": 1, **{t: 4 for t in LO.TASKS}}    # locomotion: 2 forward + 2 backward
N_SEED_OUT = 7
SUBSET_STREAM = 61_000_017


def members(xtasks, rank=False):
    """rank (--xt-rank): scores are ranks of raw scores, so unset refs are fine."""
    ts = [t for t in xtasks.split(",") if t]
    assert ts and len(set(ts)) == len(ts) and all(t in REFS for t in ts), xtasks
    assert rank or all(REFS[t] is not None for t in ts), f"xtask: set REFS first for {[t for t in ts if REFS[t] is None]}"
    return ts


def check_es(xtasks, rank=False):
    """An ES score never uses a held-out task; plain gsc holds every word group's words, so it does not go with the groups."""
    ts = members(xtasks, rank)
    assert not set(ts) & set(HELD_OUT), f"held out, never in an ES score: {sorted(set(ts) & set(HELD_OUT))}"
    assert "gsc" not in ts or not set(ts) & set(SQ.GROUPS), "gsc contains the words of every group, the held-out one included"
    return ts


def subset(xtasks, k, ep_seed, rank=False):
    """Members evaluated for this episode seed (all if k <= 0 or k >= n); sorted in member order."""
    ts = members(xtasks, rank)
    if k <= 0 or k >= len(ts):
        return ts
    rng = np.random.default_rng([int(ep_seed) & ((1 << 62) - 1), SUBSET_STREAM])
    pick = set(rng.choice(len(ts), size=k, replace=False).tolist())
    return [t for i, t in enumerate(ts) if i in pick]


def norm(t, score, test=False):
    v = (REFS_TEST if test else REFS)[t]
    if v is None:                                           # only reached with --xt-rank
        return float("nan")
    r, b = v
    return (score - r) / (b - r)


def conf():
    return {"REFS": REFS, "REFS_TEST": REFS_TEST, "RANDNET": RANDNET, "IN_C": IN_C, "NVAL": NVAL, "N_SEED_OUT": N_SEED_OUT,
            "sources": __doc__.split("REFS are FIXED")[1].split("IO (fixed")[0].strip()}
