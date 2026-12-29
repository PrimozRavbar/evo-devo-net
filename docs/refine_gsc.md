SHORT BACKPROP AFTER DEVELOPMENT, GSC (regime A; scripts/refine_gsc.py; written 2026-12-29 before launch, audit pending). No ES.
Question: does grown wiring give backprop a head start over random wiring with the same counts, and how close to the GRU does it get
for the same number of operations?
Nets: the final top parent of the 4 runs ES_gsc_fitA_s4..s7 (net seed 0, as in their TEST line). 5 epochs, Adam, batch 64, all clips.
Arms, each at lr 1e-3 and 3e-3: grown | CONTROL inswap (own weights, leaks, biases; random partners, input vectors swapped) | CONTROL
sparse (same counts, all else random, 3 settings). Setting, lr, epoch by validation after training. One control draw per run.
RULE: "grown wiring helps backprop (from this start genome)" only if grown - inswap AND grown - sparse after training are each > 0 with
one-sided paired p <= 0.05 over the 4 runs and a mean of >= +0.01. Beating sparse only = "the grown net helps, not its wiring". A miss
is "undecided", not "no help" (4 pairs need t > 2.35). Head start: the difference at every epoch is printed, no verdict.
GRU: its curve (1 seed) interpolated at the grown net's ops. Operations, not time. ES alone costs ~1.0e13 ops per run, more than the
GRU's 8.9e12 to 0.8871: no "cheaper overall" claim. Audit 1 FAIL (confounded control, setting chosen before training) -> fixed here.
VERSION 1 STOPPED 2026-12-29 (runs/trykeep/REFINE_v1broken_*.log): training was broken for every arm (constant lr, readout started from an
 ill-conditioned ridge fit; grown s5 val 0.640 -> 0.523-0.602 at every epoch). No result. Fix found on s5 with fit / validation clips only (one pass:
 val 0.581 -> 0.635-0.649 from an 8000-clip ridge start): readout lr 1e-3, cosine decay over the run, clipping on the net only. Unchanged:
 arms, rule, lrs 1e-3 / 3e-3, 5 epochs. TEST values of version 1 were printed and read, and not used for the fix.
 The SHD refinement of 2026-12-28 ("backprop adds nothing") used the same kind of start and constant lr: that conclusion is UNSAFE.
 Also changed in version 2: readout gain 10 -> 25. s5 was used to find the fix, so it is not an untouched run. A run whose chosen grown epoch is 0
 cannot support "wiring helps backprop". Audit 2 (2026-12-29): PASS; the fix raises grown +0.040, inswap +0.041, sparse +0.049 (val, one pass, s5).
