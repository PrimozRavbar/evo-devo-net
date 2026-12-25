"""Reference losses for the multi-task suite fitness (--task suite). CONTROL numbers, fixed.

Per-task normalised score s = (L_rand(N) - L) / (L_rand(N) - L_ref), L = loss (iclreg: NMSE;
dyck, parity: 1 - accuracy). L_rand(N): random sparse leaky tanh ESN with DENSE input (every neuron
sees every channel of its own task), best-by-val of a 12-point (rho, in, leak) grid, test loss of the
task's own readout on its fixed TEST data; measured once by scripts/suite_ref_table.py (CONTROL,
log runs/tasks2/CONTROL_suite_ref_table.log) at N = 32, 64, 128, 256, 512 and linearly interpolated
in log N (clamped to [32, 512]). L_gru: GRU-32 BPTT CONTROL (logs named per entry), stored in L_GRU.
The reference actually used in s is L_REF: L_GRU where GRU-32 beats the random-ESN table; where the
GRU-32 CONTROL stays at chance (delayed parity: acc ~0.5 at 3000 and 10000 steps, worse than random
ESNs) L_REF = 0 (perfect), i.e. s = fraction of the random-ESN gap to a perfect score.
Keys: task_key(cfg, task)."""
import numpy as np

REF_N = np.array([32, 64, 128, 256, 512])

# scripts/suite_ref_table.py (CONTROL), runs/tasks2/CONTROL_suite_ref_table.log
L_RAND = {
    "iclreg d2 k10": [0.9675, 0.9415, 0.8935, 0.7598, 0.5932],
    "iclreg d10 k20": [1.0110, 1.0101, 1.0147, 1.0026, 1.0027],
    "dyck k4 m16 T100": [0.2110, 0.1820, 0.1780, 0.1570, 0.1510],
    # runs/tasks2/CONTROL_suite_ref_table_parity_n{5,3}.log
    "parity n5 tau10 T30": [0.4630, 0.5010, 0.4440, 0.4110, 0.4110],
    "parity n3 tau10 T30": [0.4380, 0.3870, 0.3920, 0.3530, 0.2510],
}

# GRU-32 CONTROLs: iclreg runs/tasks2/CONTROL_icl_d2k10.log, CONTROL_icl_gru_H32.log (10k steps);
# dyck runs/tasks2/CONTROL_dyck_hard.log (k4 m16 T100, 3000 steps, acc_test 0.918);
# parity runs/tasks2/CONTROL_parity_gru32_n5tau10T30.log (3000 steps).
L_GRU = {
    "iclreg d2 k10": 0.0179,
    "iclreg d10 k20": 0.5676,
    "dyck k4 m16 T100": 1 - 0.918,
    # runs/tasks2/CONTROL_parity_gru32_{,10k_}n{5,3}tau10T30.log: chance at 3000 and 10000 steps
    "parity n5 tau10 T30": 1 - 0.479,
    "parity n3 tau10 T30": 1 - 0.515,
}
L_REF = {k: v for k, v in L_GRU.items() if not k.startswith("parity")}
L_REF.update({"parity n5 tau10 T30": 0.0, "parity n3 tau10 T30": 0.0})


def task_key(cfg, task):
    if task == "iclreg":
        return f"iclreg d{cfg.icl_d} k{cfg.icl_k}"
    if task == "dyck":
        return f"dyck k{cfg.dyck_k} m{cfg.dyck_m} T{cfg.dyck_T}"
    if task == "parity":
        return f"parity n{cfg.par_n} tau{cfg.par_tau} T{cfg.par_T}"
    raise ValueError(task)


def l_rand(key, N):
    """Random-ESN reference loss at size N (log-N interpolation of the table, clamped)."""
    return float(np.interp(np.log(max(N, 1)), np.log(REF_N), np.asarray(L_RAND[key], float)))


def s_norm(key, N, L):
    lr = l_rand(key, N)
    return (lr - L) / (lr - L_REF[key])
