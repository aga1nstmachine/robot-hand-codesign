# Session 6 — A controller that plans: predictive sampling MPC (2026-12-29)

## The big idea
The wave controller does the same motion for every hand, so a good design can look bad.
**MPC (Model Predictive Control)** adapts to each hand by *imagining futures* in the simulator:

```
every 0.05 s:
  1. current plan = motor targets for the next 0.25 s (5 "knots" of 0.05 s)
  2. make 24 noisy copies (copy 0 = the plan itself, so we never get worse)
  3. simulate every copy from the CURRENT state, 0.25 s ahead  (mujoco.rollout, 8 threads)
  4. score each imagined future: spin gained − off-center penalty − drop penalty
  5. keep the best, execute its first knot, shift the plan, repeat
```
No training needed; works for any grammar hand. RoboGrammar evaluates designs this way.

## What we built
| File | What it does |
|---|---|
| `handgen/hand.py` | adds sensors `cube_pos` and `cube_angvel` (world frame) |
| `handgen/evaluate.py` | `on_palm()` shared rule; controllers are plug-ins; spin read from sensors; episode stops on drop |
| `handgen/mpc.py` | `PredictiveSampler` — the planning controller |
| `scripts/compare_controllers.py` | scores 33 designs with wave and MPC, shows the ranking change, saves best to `results/best_mpc.json` |
| `scripts/watch_spin.py` | now `watch_spin <design> [--mpc]` (uses `argparse`) |

## Results (33 designs, ~11 s for both controllers)
| Design | Wave score (rank) | MPC score (rank) |
|---|---|---|
| random_6 (2 fingers) | 0.020 (15) | **2.549 (1)** |
| human_like_5 | 0.001 (25) | 2.446 (2) |
| circle_3 | 0.079 (4) | 1.169 (7) |
| gripper_2 | 0.000 | 0.000 |

**The ranking changes almost completely** → the controller you evaluate with decides which design
"wins". Design and control must be judged together (this is the *co-design* problem).

`gripper_2` scores 0 even with MPC: both fingers curl in one vertical plane through the cube's
center, so they physically cannot create a twist around the vertical axis. No controller can fix
a design that lacks the ability. `random_6` has 2 fingers too, but at non-opposite spots
(−135° and 0°), so its pushes are off-center and can twist.

## Exploit caught (again!)
First prototype: MPC scored ~10 turns by **flicking the cube off the palm while spinning it**.
Fix: count spin only while `on_palm`, end the episode on drop, big `DROP_PENALTY` in imagined futures.
Honest check of the winner: mean tilt 8.7°, max 49°, lifts up to ~1 cm — mostly a real spin,
with some wobbling. Could add a tilt penalty later.

## Session 5's winner was disqualified by the new rule
Re-running `score_hands` after this session: the old #1 (0.310, segments [1, 2, 4, 1, 1])
now counts as **dropped**. Its long 4-segment finger lifts the cube ~1.5 cm off the palm within
0.5 s, and the wave turned it in the air. Session 5 had no "lifted" check, so that counted.
New wave-search best: 0.178. Whether lifting is allowed is a **task-definition choice**
(`LIFT_LIMIT` in `evaluate.py`), not a fact — decide what "spin on the palm" should mean.

## Key concepts
- **Model Predictive Control**: plan → act a little → re-plan from the new state.
- **Sampling-based planning**: no gradients, just try many random variations and keep the best.
- **`mujoco.rollout`**: simulate many futures in C, in parallel — Python would be ~50× slower.
- **Sensors**: `framepos` / `frameangvel` give world-frame readings without manual math.
- **Plug-in design**: any class with `__init__(model, fingers)` + `__call__(data)` is a controller.

## Commands
```bash
.venv/bin/python -m scripts.compare_controllers
.venv/bin/python -m scripts.watch_spin results/best_mpc.json --mpc
.venv/bin/python -m scripts.watch_spin human_like_5 --mpc
.venv/bin/python -m scripts.watch_spin human_like_5          # same hand, wave controller
```

## Can I explain it?
- Why does MPC re-plan every 0.05 s instead of planning the whole 3 s once?
- Why is copy 0 of the candidates always the unchanged plan?
- Why does the ranking of designs change when the controller changes?

## Exercises
1. Set `num_samples=8` or `64` in `PredictiveSampler`. How do score and speed change?
2. Set `DROP_PENALTY = 0` and run the comparison. What does the planner do? (Watch it.)
3. Add a tilt penalty to `imagined_scores` (hint: add a `framezaxis` sensor to the cube).

## Next session
Use MPC inside the **design search** and make the search smarter than random
(e.g. keep the best designs and mutate their grammar choices).
