# Session 7 — A smarter design search: evolution (2026-12-29)

## The big idea
Random search forgets; **evolution** remembers what worked:
```
start:   12 random designs, scored with MPC          (population)
repeat:  pick a parent by tournament (2 random members, better one wins)
         copy it with ONE changed grammar choice     (mutation)
         score the child, keep the best 12           (selection)
```

## Mutation with a grammar: replay with repair
A design is a list of choices, and each choice only means something in its position.
`mutate()` forces a different option at one step, then `replay()` re-runs the grammar:
- stored choice still allowed where it lands → keep it
- not allowed anymore → pick a random allowed one (repair)
- list runs out → finish the design randomly
So every child is a valid hand. Changing a mount/length = small tweak;
changing a structure choice (add/stop a finger or segment) = bigger change.

## Another loophole closed: spinning on an edge
First prototype: evolution reached ~6 turns. Its champion spun the cube **balanced on an edge**
(tilted > 20° for 62% of the episode) — less friction, easier to turn.
Fix: new sensors for the cube's x/y/z axes; `tilt_deg()` measures how far it is from flat;
spin only counts while tilt < `MAX_TILT_DEG = 20`; MPC gets a small `TILT_PENALTY`.
With the fix, session 6's champion fell from 2.55 to 0.24 (its spin came from wobbling).
**Lesson: a better search pushes harder on every weakness in the task definition.**

## Results (budget 100 MPC evaluations per run)
| Seed | Random: best after 25 / 50 / 100 | Evolution: best after 25 / 50 / 100 |
|---|---|---|
| 0 | 1.05 / 1.10 / 2.14 | 1.18 / 1.87 / **2.69** |
| 1 | 0.90 / 1.16 / **2.52** | 1.29 / 1.73 / 2.39 |
| 2 | 0.83 / 1.36 / 1.64 | 1.48 / 2.15 / **2.56** |
| **average** | **2.10** | **2.55** |

- Evolution was ahead at 25 and 50 evaluations in **every** seed → it improves faster.
- At 100 it won 2 of 3 seeds; random got lucky once. 3 seeds is a small sample — more
  seeds would be needed to make a strong claim.
- Best hand-made design (`human_like_5`) under the same rules: 2.20. The evolved champion: **2.69**.

Champion: 5 fingers at 90°, 45°, 0°, −90°, 135° with segments [3, 1, 4, 2, 4].
Checked: mean tilt 6.9°, tilted > 20° only 3% of the time, never dropped.
Caveat: the cube is sometimes pressed ~6 mm into the palm → very large finger forces
(our motors have no force limit yet).

## What we built
| File | What it does |
|---|---|
| `handgen/hand.py` | 3 more cube sensors: `cube_xaxis`, `cube_yaxis`, `cube_zaxis` |
| `handgen/evaluate.py` | `MAX_TILT_DEG`, `tilt_deg()`, `cube_up_parts()`; spin counts only while flat |
| `handgen/mpc.py` | same flat rule in imagined futures + `TILT_PENALTY` |
| `handgen/search.py` | `replay`, `mutate`, `Scorer` (cache), `random_search`, `evolve` |
| `scripts/search_designs.py` | evolution vs random, same budget, 3 seeds; saves champion |
| `scripts/watch_spin.py` | can load a saved `tokens` design |

## Key concepts
- **Population, mutation, selection** — the three parts of an evolutionary algorithm.
- **Tournament selection** — mostly good parents, but keeps variety.
- **Cache / memoization** — never pay twice for the same design.
- **Fair comparison** — same budget, several seeds, look at the whole curve not one number.

## Commands
```bash
.venv/bin/python -m scripts.search_designs
.venv/bin/python -m scripts.watch_spin results/best_evolved.json --mpc
```

## Can I explain it?
- Why can't we just change one number in a choice list and rebuild directly?
- Why compare at 25/50/100 evaluations instead of only the final score?
- Why did the edge-spinning loophole appear only once the search got better?

## Exercises
1. Change `population` in `evolve` to 4 and to 30. Which works better with budget 100?
2. Add seeds `[3, 4, 5]`. Does evolution still win on average?
3. Add `forcerange` to the motors in `mjcf.py` (e.g. `forcelimited="true" forcerange="-0.5 0.5"`)
   and rerun. Does the champion change?

## Next session (ideas)
- Realistic motors (force limits) so designs can't win by brute force.
- More tasks: flipping the cube, other object shapes — score designs across several.
- Then RL for the best designs.
