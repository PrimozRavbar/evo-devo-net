# Audit checklist: checked first, before any code detail. One "no" = FAIL. Declaring a violation on the page does not turn it into a pass.
Sources: CLAUDE.md and the user's messages (last update 2026-12-31).
1. The shared policy AND every rule of the game evolve together by ES: how reward works (how many steps are seen, global dopamine, local dopamine, curiosity), selfish synapses (cap on an HN's
   total weight), starting N, division, thresholds, costs of calls. List every constant in the code that shapes behaviour and is NOT a gene; each needs a reason (task or framework), else FAIL.
2. Reward and learning cost during development clearly below backprop: at most 1x the forward pass of that phase, everything counted. Final goal < 0.1x.
3. Fitness of a genome = across many tasks: score after a SHORT training after development, how little training it needs, and total cost (development + reward + learning + training).
   Compared with backprop on a standard net at the same total cost.
4. Development: no backprop, no credit to single HNs, every change decided by the shared policy or by an evolved rule of the game the user asked for.
5. Held-out tasks never touched by the ES or by choices made by hand.
6. No hidden cap on N; N >> P is the goal: report N, P, N/P every time.
7. No right answer reaches development. Wrong-reward check present.
8. Every seed reported, failures included. Controls marked CONTROL. A claim needs its bar run first.
9. Does the design do what the user last asked for? Quote the request and compare. Name anything asked for that is missing.
