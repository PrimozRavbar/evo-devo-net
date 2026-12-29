SHORT BACKPROP AFTER DEVELOPMENT, GSC (regime A; scripts/refine_gsc.py; written 2026-12-29 before launch, audit pending). No ES.
Question: does grown wiring give backprop a head start over random wiring with the same counts, and how close to the GRU does it get
for the same number of operations?
Nets: the final top parent of the 4 runs ES_gsc_fitA_s4..s7 (net seed 0, as in their TEST line). 5 epochs, Adam 3e-3, batch 64, all
training clips; same for the CONTROL (sparse random net, same N and per-HN counts, setting by validation). Epoch by validation.
RULE: "grown wiring helps backprop" only if grown - sparse AFTER training is > 0 with one-sided paired p <= 0.05 over the 4 runs AND the
mean gain is >= +0.01. Epoch-0 scores, every epoch and ops are printed. Beating the GRU at equal ops: compare each grown net at its
chosen epoch with the logged GRU curve (runs/shd_ctl/sub_gsc_gru128_fm.log: 0.7503 at 9.9e11, 0.8110 at 2.0e12 ops), at the next GRU
point above its ops. ES (~1.0e13 ops per run) and development are stated separately and not hidden. One control draw per run.
