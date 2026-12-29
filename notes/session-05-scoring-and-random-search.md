# Session 5 — Scoring hands and the first design search (2026-12-29)

## The big idea
To say "hand A is better than hand B" we need four pieces:

| Piece | Question | Our first version |
|---|---|---|
| Task | What should the hand do? | spin the cube around the vertical axis |
| Controller | How do the motors move? | `WaveController` — rhythm shifted by each finger's angle |
| Episode | How long do we test? | 3 simulated seconds |
| Score | One number for "how well" | turns of the cube (either direction); 0 if dropped |

Then **random search** = generate many designs, score each, keep the best.
This closes the loop: `grammar → hand → simulate → score → pick best`.

## What we built
| File | What it does |
|---|---|
| `handgen/evaluate.py` | `WaveController`, `SpinTask` (step-by-step sim + spin counting), `evaluate_spin()` |
| `scripts/score_hands.py` | scores hand-made hands, random-searches 100 designs, saves the best to `results/best_random.json` |
| `scripts/watch_spin.py` | rebuilds a saved design from its choices and plays the task in real time |
| `scripts/make_hands.py` | now has the `__main__` guard so `designs` can be imported |

## Results (seed 0)
| Design | Score (turns in 3 s) |
|---|---|
| gripper_2 | 0.000 — two facing fingers can squeeze, not twist |
| circle_3 | 0.079 |
| human_like_5 | 0.001 |
| **best of 100 random** (5 fingers, segments [1, 2, 4, 1, 1]) | **0.310** |

100 designs scored in ~4 s; 7 dropped the cube. Replaying the best gave exactly 0.310 again:
the simulation is **deterministic**, which makes comparisons fair.

## A bug we caught (important lesson)
The first prototype read the cube's yaw angle from its orientation and reported a hand
doing **4 turns**. Inspecting it showed the cube was *tumbling*, not spinning — reading
an angle from a tilted cube gives nonsense. Fix: **add up spin speed × timestep** around
the world's vertical axis. Lesson: **when a score looks too good, inspect it before trusting it.**
Optimizers are very good at finding bugs in your scoring.

## Key concepts
- **Angular velocity frames**: a freejoint's angular velocity is in the *body's* frame.
  `rotation_matrix @ omega_local` converts it to the world frame.
- **Vectorized numpy**: `WaveController` computes all motor targets in one line, no loop.
- **`launch_passive`**: the viewer only draws; *our* loop steps physics + controller.
- **Determinism + seeds**: same inputs → same outputs → reproducible experiments.

## Limits of today's approach
- The wave controller is the same for every hand. A design might be great but
  scored badly because the wave doesn't suit it. → next: a controller that *adapts*
  to each hand (sampling-based MPC, like RoboGrammar), later RL.
- Random search ignores what it learned from earlier designs. → later: smarter search.

## Commands
```bash
.venv/bin/python -m scripts.score_hands
.venv/bin/python -m scripts.watch_spin
```

## Can I explain it?
- Why does `gripper_2` score 0?
- Why did the angle-based measurement fail on a tumbling cube?
- Why is a list of grammar choices enough to save a design?

## Exercises
1. Set `NUM_RANDOM = 500`. Does the best score improve? How long does it take?
2. Try `evaluate_spin(fingers, freq=1)` or `amp=40` for the best design. Is 2 Hz the best rhythm?
3. Change `SEED`. Is the best design similar (fingers, segments) across seeds?
