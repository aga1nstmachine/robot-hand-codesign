# Session 11 — Screwing task (2026-12-29) — IN PROGRESS (paused)

## Status when paused
Done: bolt + nut model, physics test, `ScrewTask` + MPC objective, spin-vs-screw comparison.
Still to do: check the "free turns" baseline (see open question below), evolve a screwing
champion, finish these notes, commit.

## The big idea
A new task needs only two new pieces, because the rest is reused:
- an **object** (a nut that screws along a bolt), and
- an **objective** for MPC (how much did the nut turn clockwise?).
The grammar, the hands, MPC and the scoring loop are unchanged.

## Modeling a thread in MuJoCo (`handgen/objects.py`)
A real thread is hard to simulate with contacts, so we fake it with joints:
- `nut_slide` (slide joint, up/down) + `nut_turn` (hinge around the bolt)
- an **equality constraint** links them: turn = (2π / pitch) × slide, pitch = 2 mm per turn
- `frictionloss` (0.003 N·m) = thread friction; `damping` (0.0005) = grease-like resistance
- `solreffriction "0.005 1"` = firmer friction, less slow creep
- `contact exclude` palm–nut: the solid hex mesh overlaps the bolt (a real nut has a hole)

### Bug we found and fixed
Written as slide = (pitch/2π) × turn, gravity pulled the nut straight down (22.9 mm, no turning)
and it spun 380 turns/s. MuJoCo equality constraints are *soft*; with this direction the error is
tiny in meters, so it barely gets corrected. Swapping it (turn as the output) fixed it.
**Lesson: test new physics alone before putting a hand on it** (`scripts/test_screw.py`).

### Physics test results (`scripts/test_screw.py`, no fingers, twist applied directly)
- exactly 2.00 mm per turn; clockwise moves the nut down
- with no twist the nut stays put (self-locking, like a real nut)
- 0.01 N·m twist ≈ 2.2 turns/s
- a twist below friction (0.002 N·m) still creeps ~0.05 turns/s (was 0.17 before `solreffriction`)

## The screw task (`handgen/screw.py`)
Same four pieces as spin: task = tighten the nut, controller = MPC with `screw_objective`,
episode = 3 s, score = turns tightened (negative = loosened). No "dropped" rule: the joints keep
the nut on the bolt. `PredictiveSampler` now takes an `objective=` function (spin is the default),
which was a refactor of `mpc.py` — spin scores were checked to be identical before and after.

## Is a good spinner a good screwer? (`scripts/screw_vs_spin.py`, 24 designs, 3 seeds each)
| design | fingers | spin | spin rank | screw (turns) | screw rank |
|---|---|---|---|---|---|
| random_2 | 5 | 0.27 | 9 | **0.227** | 1 |
| spin_champion | 5 | **0.91** | 1 | 0.164 | 2 |
| human_like_5 | 5 | 0.19 | 14 | 0.136 | 3 |
| random_6 | 2 | 0.66 | 2 | 0.087 | 11 |
| circle_3 | 3 | 0.42 | 5 | 0.086 | 13 |
| random_7 | 2 | 0.44 | 3 | 0.006 | 21 |

**Rank correlation: +0.10** → almost unrelated. A hand good at one task is not automatically good
at another, so the design must be optimized *for the task* (or for several tasks together).
All three top screwers have 5 fingers.

### Open question to check next time
Many designs score ~0.084–0.09 turns, even `gripper_2` and `random_15`, which spin 0.00.
Suspicion: that is a **free baseline** — the nut creeps down under its own weight (the slow creep
from the physics test), not real screwing. Next step: run the screw task with a hand that never
touches the nut and subtract that baseline (or reduce creep further) before evolving.

## Files so far
| File | What it does |
|---|---|
| `handgen/objects.py` | NEW: `add_cube` (moved from hand.py) and `add_nut` (bolt, hex nut, thread) |
| `handgen/hand.py` | `make_hand_xml(fingers, obj="cube" / "nut" / None)` |
| `handgen/mpc.py` | `spin_objective` function; `PredictiveSampler(objective=...)` |
| `handgen/screw.py` | NEW: `screw_objective`, `ScrewTask`, `evaluate_screw`, `average_screw_score` |
| `scripts/test_screw.py` | NEW: physics test of the nut with no fingers |
| `scripts/screw_vs_spin.py` | NEW: scores 24 designs on both tasks, rank correlation |

## Commands
```bash
.venv/bin/python -m scripts.test_screw
.venv/bin/python -m scripts.screw_vs_spin
```

## Can I explain it?
- Why model the thread with two joints and an equality instead of real thread contacts?
- Why did the direction of the equality matter?
- Why does a +0.10 rank correlation mean we must optimize per task?
