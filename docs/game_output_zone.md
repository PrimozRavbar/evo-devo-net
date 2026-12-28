# Game OUTPUT ZONE (design v1, 2026-12-28; design audit FAIL; ON HOLD: needs the USER's yes, see docs/brief.md; not built)
Reason (general, about the task interface): so far the trained ridge head reads every HN, so any large set of random cells
already gives good features (random nets: SHD 0.82-0.85, GSC 0.736) and connections are optional. In standard networks and
in closed-loop tasks the outside world reads a fixed set of output units, and signals must travel through the net to them.
Rules: TRY-AND-KEEP unchanged (offers, 6 local features, policy decides every change), plus one I/O layout rule:
1. A fixed output zone of 32 HNs on the side opposite the inputs, present from the start, protected like motor HNs. The ridge
   head reads [final, mean] state of these 32 HNs only. They receive no direct input channels.
2. All other HNs (up to N 256) influence the score only through connections the policy makes. Nothing is pre-wired.
3. ES, costs, seeds, selection as in the GSC screen. Fitness = accuracy of the 32-HN head.
Reported beside the main score: the same net with the full readout, so the restriction cannot be sold as a gain, and
references with the SAME 32-unit readout: a random net of N 256 / 1024 (best global gain by validation) and a small RNN
trained by backprop with 32 output units.
ROOM CHECK FIRST (no evolution, CONTROL): the game is worth running only if, with a 32-HN readout, the backprop RNN beats the
best-gain random net by >= 0.10 on GSC; otherwise structure cannot show here either.
SCREEN RULE (2 seeds): (i) and (ii) exactly as RULE v2 of docs/game_try_and_keep.md; both needed for a PASS.
For the auditor: is a restricted readout an I/O rule (allowed) or a rule aimed at an observed failure / forced structure
(not allowed)? Is the comparison honest?
