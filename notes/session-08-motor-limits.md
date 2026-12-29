# Session 8 — Realistic motors: torque limits (2026-12-29)

## The big idea
**Torque** = twisting force, in newton-meters (N·m).
`fingertip force (N) = torque (N·m) ÷ distance from joint to fingertip (m)`.
Our position servos make `torque = kp × (target − angle)` — with **no cap**, a design could win
by squeezing very hard, which a real hand of this size couldn't do.

Rule of the session: **measure first, then limit.**

## Measured before the limit (scripts/motor_report.py)
| Design | Peak torque | Cube pressed into palm |
|---|---|---|
| session 7 champion | 0.56 N·m (every motor 0.32–0.56) | 5.9 mm |
| human_like_5 | 0.49 N·m | 3.3 mm |

0.4 N·m on a fingertip joint 2 cm from the tip ≈ 20 N ≈ 75× the cube's weight.
Hobby micro servos are roughly 0.1–0.2 N·m.

## The change
`handgen/mjcf.py`: `MOTOR_TORQUE_LIMIT = 0.1` and every motor gets
`forcelimited="true" forcerange="-0.1 0.1"`. MuJoCo clamps the torque no matter what the
controller asks. One edit applies to every hand because all fingers are built by `add_finger()`.

## Effect on known designs (MPC)
| Design | Before | With 0.1 N·m limit |
|---|---|---|
| session 7 champion | 2.69 | **0.65** — its win relied on strength |
| human_like_5 | 2.20 | **1.68** — now #1 of the 33 compared |

## Re-running evolution under the new rules (budget 100, seeds 0–2)
| Seed | Random 25 / 50 / 100 | Evolution 25 / 50 / 100 |
|---|---|---|
| 0 | 1.29 / 1.29 / 1.36 | 0.65 / 0.95 / **1.50** |
| 1 | 1.27 / 1.27 / 1.27 | 0.59 / 1.12 / **1.67** |
| 2 | 1.52 / 1.52 / 1.52 | 1.52 / 1.52 / **2.11** |
| **average** | 1.38 | **1.76** |

- Evolution won **all 3 seeds** this time.
- Random search got lucky early, then **stalled** (no improvement after 25 tries in 2 seeds).
  Evolution started slower but kept improving — it builds on what works.
- New champion **2.11** (beats human_like_5's 1.68): 5 fingers at −45°, −135°, 90°, 0°, 135°,
  mostly many **short 2 cm segments** — unlike the long-segment winners with unlimited motors.
  Checked: mean tilt 7.2°, tilted > 20° only 6% of the time, never dropped, all motors ≤ 0.1 N·m.

**Lesson: the constraints you set decide what "best" looks like.** Change the motors,
and a different body shape wins.

## Still open
The cube still sinks up to 3.8 mm into the palm. Likely MuJoCo's soft-contact default with a
very light (27 g) cube and many fingers pressing at once — a contact-settings question
(`solref` / `solimp`), not motor strength. To investigate separately.

## What we built
| File | What it does |
|---|---|
| `handgen/mjcf.py` | `MOTOR_TORQUE_LIMIT`, `forcerange` on every motor |
| `scripts/motor_report.py` | runs one episode, prints peak/average torque per motor and cube sink |

## Key concepts
- **Torque, lever arm, fingertip force.**
- **Actuator saturation**: the controller asks, the motor delivers only up to its limit.
  With MPC, average torques were 0.07–0.09 N·m — it now uses almost all the strength it has.
- **`d.actuator_force.copy()`**: MuJoCo reuses arrays; copy before storing.
- **Re-optimize after changing the rules** — old champions were bred for old rules.

## Commands
```bash
.venv/bin/python -m scripts.motor_report results/best_evolved.json --mpc
.venv/bin/python -m scripts.search_designs
.venv/bin/python -m scripts.watch_spin results/best_evolved.json --mpc
```

## Can I explain it?
- How does a torque limit turn into a fingertip force limit? Why do longer fingers push less hard?
- Why did the session 7 champion lose so much, while human_like_5 lost less?
- Why should we re-run the search after changing the motor limit?

## Exercises
1. Set `MOTOR_TORQUE_LIMIT = 0.05` and `0.2`. How does human_like_5's score change?
2. Run `motor_report` on `circle_3 --mpc`. Which motors work hardest? Why those?
3. Give each segment's motor a limit that depends on the segment (e.g. stronger at the base).
