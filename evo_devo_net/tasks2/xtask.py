"""--task xtask (--xtasks shd,gsc,waterworld,fourrooms,breakout,freeway,crafter): ONE genome, one cross-task ES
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
  waterworld: RAND = zero-thrust policy +18.73 (32 eps, the bar; uniform random -148.0 runs/explore_gap/
    waterworld_random0_s0.log), BP = PPO GRU64 60 min ret50 +145.63 (runs/explore_gap/waterworld_gru64_60min_s0.log).
  fourrooms: RAND = random policy 0.0490 (runs/explore_gap/closed_refs_fourrooms.log, same encoding / closed
    TEST seed), BP = PPO GRU64 15 min ret50 0.5958 (runs/explore_gap/fourrooms_gru64_s0.log).
  breakout / freeway: RAND = uniform random policy ret100 0.40 / 0.10 (runs/gapcheck/minatar_*_noop.log; that arm
    is uniform random actions), BP = PPO CNN 10 min ret100 8.76 / 61.00 (runs/gapcheck/minatar_*_cnn.log).
  crafter: RAND = random policy ret50 1.42 (runs/explore_gap/crafter_random0_s0.log), BP = PPO GRU64 15 min ret50
    3.64 (runs/explore_gap/crafter_gru64_s0.log). Score = mean episode return (not the achievement score); the
    refs saw 32x32x3 pooled pixels, the game sees 16x16x3 (closedloop.py).
IO (fixed I/O layout game rules, not genes): in_C per member = channels of one input group (shd/gsc 5 as the
seqcls screens, waterworld 13, fourrooms 10 = one view cell, breakout 4 / freeway 7 / crafter 3 = one pixel); the
genome's in_C gene is not used in xtask. Closed members: n_seed_out N_SEED_OUT motor seeds, out_cols 1, input
columns clamped to W - out_cols - 1 (as gamegene.fix for closed tasks), NVAL scored episodes in the ES fitness."""
import numpy as np

REFS = {                                 # (RAND, BP) of the ES fitness (val)
    "shd": (0.4203, 0.6910),
    "gsc": (0.2993, 0.8327),
    "waterworld": (18.73, 145.63),
    "fourrooms": (0.0490, 0.5958),
    "breakout": (0.40, 8.76),
    "freeway": (0.10, 61.00),
    "crafter": (1.42, 3.64),
}
REFS_TEST = {**REFS, "shd": (0.6170, 0.8057), "gsc": (0.6009, 0.8871)}
SEQCLS = ("shd", "gsc")
IN_C = {"shd": 5, "gsc": 5, "waterworld": 13, "fourrooms": 10, "breakout": 4, "freeway": 7, "crafter": 3}
NVAL = {"waterworld": 2, "fourrooms": 10, "breakout": 5, "freeway": 1, "crafter": 2}
N_SEED_OUT = 7
SUBSET_STREAM = 61_000_017


def members(xtasks):
    ts = [t for t in xtasks.split(",") if t]
    assert ts and len(set(ts)) == len(ts) and all(t in REFS for t in ts), xtasks
    return ts


def subset(xtasks, k, ep_seed):
    """Members evaluated for this episode seed (all if k <= 0 or k >= n); sorted in member order."""
    ts = members(xtasks)
    if k <= 0 or k >= len(ts):
        return ts
    rng = np.random.default_rng([int(ep_seed) & ((1 << 62) - 1), SUBSET_STREAM])
    pick = set(rng.choice(len(ts), size=k, replace=False).tolist())
    return [t for i, t in enumerate(ts) if i in pick]


def norm(t, score, test=False):
    r, b = (REFS_TEST if test else REFS)[t]
    return (score - r) / (b - r)


def conf():
    return {"REFS": REFS, "REFS_TEST": REFS_TEST, "IN_C": IN_C, "NVAL": NVAL, "N_SEED_OUT": N_SEED_OUT,
            "sources": __doc__.split("REFS are FIXED")[1].split("IO (fixed")[0].strip()}
