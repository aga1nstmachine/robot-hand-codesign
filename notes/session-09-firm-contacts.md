# Session 9 — Firm contacts, and why our earlier scores were too good (2026-12-29)

## The big idea
MuJoCo contacts are **soft on purpose**: touching shapes may overlap slightly and are pushed
apart like a stiff spring + shock absorber (perfectly rigid contacts are numerically unstable).

| Setting | Meaning | MuJoCo default |
|---|---|---|
| `solref = "timeconst dampratio"` | how fast an overlap is corrected (smaller = firmer); damping (1 = no bounce) | `0.02 1` |
| `solimp` | how strongly a contact resists, depending on overlap depth | `0.9 0.95 0.001 0.5 2` |

The spring scales with mass, so a **light** object (our 27 g cube) overlaps more under the same push.
Rule of thumb: keep `timeconst ≥ 2 × timestep` (here ≥ 0.004 s).

## Step 1 — measure properly
Session 8 estimated sinking from the cube's *height* (3.8 mm). That misses fingers pushing into
the cube's *sides*. MuJoCo reports every contact's real overlap (`contact.dist` < 0), so
`cube_overlap_mm()` now measures it directly:

| Design | deepest overlap | average while touching |
|---|---|---|
| session 8 champion | **9.7 mm** (a third of the 30 mm cube!) | 2.4 mm |
| human_like_5 | 9.1 mm | 1.8 mm |

## Step 2 — sweep stiffness (`scripts/contact_sweep.py`)
| Setting | human_like_5 score / avg overlap | champion score / avg overlap |
|---|---|---|
| default | 1.68 / 1.83 mm | 2.11 / 2.42 mm |
| timeconst 0.01 | 1.27 / 0.83 mm | 0.89 / 0.90 mm |
| **timeconst 0.005** | 0.23 / 0.16 mm | 0.67 / 0.28 mm |
| firm solimp | 0.88 / 1.26 mm | 1.59 / 1.69 mm |
| both firm | 0.00 / 0.01 mm | 0.47 / 0.07 mm |
No setting caused instability warnings.

**Key finding: the firmer the contacts, the lower the scores.** Much of the earlier spinning came
from fingertips sinking millimeters into the cube and dragging it like a gear tooth —
a simulation artifact, not something a real hand could do.

## Step 3 — why did firm contacts drop some scores to 0?
Two real causes, found by testing:
1. **Fingers now collide with the palm** when curling (they used to sink through it). Correct physics.
2. **The planner's penalties scared it away.** Under firm contacts spin is harder to get, so the
   tilt/off-center penalties outweighed it and "don't touch the cube" looked safest.
   Without penalties: 0 → 0.86 turns. → penalties lowered to 0.3×.

## Step 4 — the planner is noisy
Same hand, same everything, different planner seed: human_like_5 scored **0.55, 0.04, 0.00**.
With firm contacts, finding a good motion by random sampling is hard, so one episode is partly luck.
64 samples instead of 24 didn't remove the noise (and doubled the time).
→ New `average_score()`: average 3 planner seeds per design. 3× the cost, far fairer comparisons.

## Re-scored under the new rules (firm contacts, average of 3 runs)
| Design | Session 8 | Now |
|---|---|---|
| session 8 champion | 2.11 | 0.67 |
| circle_3 | 0.43 | 0.42 — its spinning was real all along |
| human_like_5 | 1.68 | 0.19 — mostly from fingers sinking into the cube |
| gripper_2 | 0 | 0 |

## Re-running evolution under the new rules (100 designs × 3 MPC runs each, ~13 min)
| Seed | Random 25 / 50 / 100 | Evolution 25 / 50 / 100 |
|---|---|---|
| 0 | 0.66 / 0.66 / 0.66 | 0.66 / 0.67 / **0.78** |
| 1 | 0.54 / 0.59 / 0.59 | 0.52 / 0.58 / **0.91** |
| 2 | 0.44 / 0.53 / 0.66 | 0.64 / 0.64 / **0.67** (barely) |
| **average** | 0.64 | **0.79** |
Evolution won all 3 seeds again (seed 2 only by 0.01).

## The winner's curse
Picking the best of 100 noisy scores picks partly the *luckiest*. Re-scoring the champion on
**10 fresh planner seeds** (never used in the search):
| Design | Search score | Fresh seeds 3–12: mean (min–max) |
|---|---|---|
| champion | 0.91 | **0.51** (0.18–0.86) |
| circle_3 | — | 0.36 (0.00–0.57) |
So the champion's true level is ~0.5, not 0.9 — but it is still better than circle_3.
**Always re-test a winner on fresh data before believing its score.**

Champion: 5 fingers at 135°, 0°, −45°, 45°, 90°; segments [1, 3, 1, 4, 2].
Physics check: average overlap 0.19 mm (was 2.4 mm before this session), never tilted > 20°,
motors within the 0.1 N·m limit.

## What changed in the code
| File | Change |
|---|---|
| `handgen/mjcf.py` | `CONTACT_SOLREF = (0.005, 1.0)`, `CONTACT_SOLIMP` (default) on every geom |
| `handgen/evaluate.py` | `cube_overlap_mm()`; `average_score()` |
| `handgen/mpc.py` | penalties lowered: off-center 3.0, tilt 0.003 |
| `scripts/motor_report.py` | also prints the real overlap |
| `scripts/contact_sweep.py` | **new**: compares contact settings |
| `scripts/search_designs.py` | scores each design as the average of 3 MPC runs |

## Key concepts
- **Soft contacts, solref/solimp, timestep rule.**
- **Simulation artifacts**: an optimizer will happily exploit unrealistic physics. Check the
  simulator itself, not only the score.
- **Noisy evaluation**: if one measurement is partly luck, average several before comparing.
- **Measure directly**: an indirect measure (height) hid most of the problem.

## Can I explain it?
- Why does a light object sink further into a soft contact than a heavy one?
- How can a finger "sunk into" the cube help spin it?
- Why average 3 runs per design instead of using one?

## Exercises
1. In `contact_sweep.py`, add `timeconst 0.004`. Still stable? What happens at 0.002?
2. Run `average_score` on `circle_3` with `repeats=10`. How far are single runs from the average?
3. Make the cube heavier (density in `hand.py`) and rerun the sweep at the default setting. Less overlap?
