# The process: how this project was built

This document records how the project was built, step by step, over 11 working sessions
on the night of 28–29 December 2026. Each step lists what was built, why, what went wrong
and what changed. It is meant for comparing this approach with published work on robot hand
co-design. A short checklist of comparison points is at the end.

The detailed learning notes for every session are in [`notes/`](notes/). The git history has
one commit per session, so each step can be checked out and run on its own.

**How it was made:** M Shahriar Iqbal built it as a learning project with Claude (Anthropic's AI
assistant, in Claude Code) acting as a tutor and pair programmer. Claude proposed each step and
wrote most of the code with explanations; Shahriar reviewed every file, ran every experiment and
chose the direction at each step.

---

## 1. Goal and overall approach

**Question:** can a computer design the *body* of a robot hand, not just its control, by
generating many hands from rules and testing each one in physics simulation?

**Idea taken from:** RoboGrammar (Zhao et al., SIGGRAPH Asia 2020), which uses a graph grammar
to generate robot designs and evaluates each one with model predictive control.

**What this project does differently from RoboGrammar:**
- a small custom grammar for **hands** (palm + fingers), written in Python, outputting MuJoCo XML,
  instead of RoboGrammar's C++/Bullet code for legged robots;
- **in-hand manipulation tasks** (spin a cube, screw a nut) instead of locomotion;
- **evolutionary search** over the grammar's choice lists instead of graph heuristic search;
- MPC is compared with a **reinforcement-learning** policy on the same hand.

**The design loop:**
```
grammar choices -> tokens -> finger specs -> MJCF XML -> MuJoCo model
      ^                                                       |
      |                                  controller (MPC or RL) runs a 3 s episode
      |                                                       |
  search (random / evolution)  <------------  score (turns of the object)
```

**Tools:** Python 3.14, MuJoCo 4.2.0, NumPy, Gymnasium + Stable-Baselines3 (PPO) + PyTorch (CPU).
Hardware: a laptop with 8 CPU threads (an RTX 4060 GPU was used only to render videos).

---

## 2. Step by step

### Session 1 — One finger by hand
- Wrote `models/finger.xml`: 3 capsule segments, 3 hinge joints, 3 position servos.
- Concept: in MJCF, **nesting bodies attaches them**; the nesting is the kinematic chain.

### Session 2 — Fingers from code
- `handgen/mjcf.py`, `handgen/finger.py`: Python builds the finger XML from a list of segment
  lengths with `xml.etree.ElementTree`, so the length list is the design.

### Session 3 — Palm and fingers
- `handgen/hand.py`: a fixed 10 × 10 cm palm facing up, fingers mounted on a 4 cm radius circle,
  each turned (yaw) to curl toward the center.
- Three hand-made reference designs: `gripper_2` (2 facing fingers), `circle_3`, `human_like_5`.

### Session 4 — The grammar
- `handgen/grammar.py`: a context-free grammar.

  | Symbol | becomes | meaning |
  |---|---|---|
  | `HAND` | `palm FINGER FINGERS` | at least 2 fingers |
  | `FINGERS` | `FINGER FINGERS` or `FINGER` | add a finger or stop |
  | `FINGER` | `finger MOUNT LEN CHAIN` | mount spot + first segment |
  | `CHAIN` | `LEN CHAIN` or nothing | add a segment or stop |
  | `MOUNT` | one of 8 spots, every 45° | where it sits |
  | `LEN` | S / M / L = 2 / 3.5 / 5 cm | segment length |

- Extra constraints: at most 5 fingers, at most 4 segments per finger, one finger per mount.
- **Leftmost derivation**, so a design is exactly its **list of choices**. This makes designs easy to
  save, replay and mutate.
- Design space: 2–5 fingers × 8 mounts × 1–4 segments × 3 lengths.

### Session 5 — Scoring and random search
- The four pieces of an evaluation: **task** (spin a 3 cm, 27 g cube on the palm around the vertical
  axis), **controller** (first a fixed "wave" rhythm), **episode** (3 s), **score** (turns).
- `handgen/evaluate.py`, `scripts/score_hands.py`: random search over 100 designs in ~4 s.
- **Bug:** the first score read the cube's yaw angle and reported 4 turns for a cube that was
  tumbling. Fixed by integrating the angular velocity around the world vertical axis.
- Lesson: when a score looks too good, inspect it before trusting it.

### Session 6 — A controller that adapts: predictive sampling MPC
- `handgen/mpc.py`: every 0.05 s, take the current plan (5 knots × 0.05 s of motor targets),
  make 24 noisy copies (noise 0.4 rad; copy 0 is the plan itself), simulate all of them 0.25 s
  ahead from the current state with `mujoco.rollout` on 8 threads, score each imagined future,
  execute the first knot of the best one.
- The design ranking changed almost completely compared with the wave controller.
  `gripper_2` still scores 0: both fingers curl in one plane through the cube's center, so no
  controller can make it twist the cube. **Design and control must be judged together.**
- **Exploit:** MPC flicked the cube off the palm while spinning it (~10 turns). Fixed with an
  `on_palm` rule (dropped or lifted more than 3 cm ends the episode) and a large drop penalty
  inside the planner.

### Session 7 — Evolutionary search
- `handgen/search.py`: population 12, tournament selection (2 random members, the better one
  becomes the parent), mutation = force a different option at one step of the choice list, then
  **replay with repair** (choices that are no longer allowed are re-drawn at random), so every
  child is a valid hand. A cache avoids scoring the same design twice.
- **Exploit:** the champion spun the cube balanced on an edge (tilted > 20° for 62% of the
  episode). Fixed: spin counts only while the cube is within 20° of flat (cube axis sensors), and
  the planner gets a small tilt penalty.
- Evolution vs random search, 100 evaluations, 3 seeds: 2.55 vs 2.10 average best.

### Session 8 — Realistic motors
- Measured peak joint torques of 0.56 N·m (about 20 N at a fingertip, 75× the cube's weight).
- Capped every motor at **0.1 N·m** (`forcerange`), close to a hobby micro servo.
- The session 7 champion fell from 2.69 to 0.65; it had won by strength. A new search found a
  different body: many short 2 cm segments. **The constraints decide what "best" looks like.**

### Session 9 — Firm contacts and fair scoring
- Measured real contact penetration with `contact.dist`: fingertips sank up to 9.7 mm into the
  cube and dragged it like gear teeth. This is a simulation artifact.
- Contact sweep: the firmer the contacts, the lower the scores. Chose `solref = 0.005 1`
  (average overlap 0.16–0.28 mm).
- Under firm contacts MPC became noisy (same hand: 0.55, 0.04, 0.00 on 3 planner seeds), so
  every design is now scored as the **average of 3 planner seeds**.
- Planner penalties were lowered to 0.3×: otherwise "don't touch the cube" looked safest.
- **Winner's curse:** the best of many noisy scores is partly the luckiest, so the champion was
  re-scored on 10 fresh planner seeds that the search never saw.

### Session 10 — Reinforcement learning
- `handgen/rl_env.py`: a Gymnasium environment around the spin task (48 observations, one action
  per motor in −1..1, a decision every 0.05 s, reward = spin gained, −1 for a drop, random cube
  start each episode).
- PPO (Stable-Baselines3), MLP with two hidden layers of 128 units, 8 parallel environments,
  3 M steps in 21.7 min on the CPU. Training reward was still rising at the end.

### Session 11 — Screwing task (in progress)
- `handgen/objects.py`: a hex nut on a bolt fixed to the palm. The thread is modeled as a slide
  joint + a hinge joint linked by an **equality constraint** (2 mm pitch), with thread friction
  (`frictionloss` 0.003 N·m), damping and firmer friction (`solreffriction`).
- **Bug caught by testing the physics alone** (`scripts/test_screw.py`): written as
  slide = (pitch/2π) × turn, the soft constraint let the nut drop 23 mm without turning. Written as
  turn = (2π/pitch) × slide, it works: exactly 2.00 mm per turn, self-locking under gravity.
- `handgen/screw.py`: the planner takes a pluggable objective, so the same MPC can spin or screw.
- **Open issue:** a slow creep remains; many designs get ~0.085 "free" turns even without touching
  the nut. This baseline must be measured and removed before evolving a screwing champion.

---

## 3. Results (simulation only)

**Search under the final spin rules** (firm contacts, 0.1 N·m motors, 3-run average,
100 designs per run):

| Seed | Random search | Evolution |
|---|---|---|
| 0 | 0.66 | 0.78 |
| 1 | 0.59 | 0.91 |
| 2 | 0.66 | 0.67 |
| **Average** | **0.64** | **0.79** |

Score = turns of the cube in 3 s, counted only while it is flat and on the palm.
The evolved champion (5 fingers) averages **0.51 turns** on fresh planner seeds.

**RL vs MPC on the same 10 random starts, champion hand:**

| | RL (PPO) | MPC |
|---|---|---|
| Mean score | 0.37 | 0.64 |
| Better on | 1 / 10 | 9 / 10 |
| Worst / best | 0.23 / 0.51 | 0.00 / 0.99 |
| Compute per episode | 0.08 s, 1 core | 0.58 s, 8 threads |

**Spin vs screw (24 designs):** rank correlation **+0.10**. A good spinner is not automatically a
good screwer, so a hand has to be optimised for its task (or several tasks together).

**How the champion's score changed as the simulation became more realistic:**

| Rules | Champion score |
|---|---|
| Session 7 (unlimited torque, soft contacts) | 2.69 |
| Session 8 (0.1 N·m motors) | 2.11 (re-evolved) |
| Session 9 (firm contacts, averaged) | 0.79 (re-evolved), 0.51 on fresh seeds |

Most of the early performance came from simulation artifacts, not from good design.

---

## 4. Recurring lessons

1. **Optimisers find the holes in the task definition.** Six loopholes had to be closed: tumbling
   measured as spin, flicking the cube off the palm, spinning on an edge, unlimited torque, fingers
   sinking into soft contacts, and a thread constraint that let the nut fall.
2. **Test new physics alone** before putting a hand and an optimiser on top of it.
3. **Compare fairly:** same budget, several seeds, averaged noisy scores, re-scoring of winners on
   fresh seeds.
4. **Re-optimise after changing the rules:** old champions were bred for old rules.
5. **Design and control are coupled:** the controller used for evaluation decides which design wins.

---

## 5. Limitations

- Everything is in simulation; no hand has been built or tested.
- The hand model is simple: capsule segments, one hinge per joint, all in the finger's plane, a
  fixed palm, position servos.
- Contact, friction and the nut's thread are approximations; results depend on contact settings.
- Search budgets are small (100 designs, 3 seeds), so the evolution vs random difference is
  suggestive, not conclusive.
- MPC is sampling-based and noisy; RL was trained for only 22 minutes on one hand.
- Only two tasks; flipping is planned but not built.

---

## 6. Points for comparing with other robot-hand co-design work

When reading another paper, these are the questions to put side by side with this project:

| Aspect | This project |
|---|---|
| Design representation | context-free grammar; a design is a list of discrete choices |
| Design space | 2–5 fingers, 8 mount spots, 1–4 segments of 3 lengths; planar finger joints |
| Morphology optimiser | evolution (population 12, tournament, one-choice mutation + repair) vs random search |
| Controller during design search | sampling-based MPC (predictive sampling), no training per design |
| Learned controller | PPO, trained only for the final champion |
| Tasks | in-hand spin of a cube; screwing a nut on a bolt |
| Objective | turns of the object in 3 s, with flat / on-palm rules |
| Physical realism | 0.1 N·m torque limit, firm contacts, thread friction |
| Simulator | MuJoCo 4.2 on CPU |
| Compute | about 2 min per search run (100 designs × 3 MPC runs); 13 min for the full comparison (2 methods × 3 seeds) |
| Evaluation of the final design | re-scored on fresh controller seeds; RL vs MPC on identical starts |
| Real hardware | none |

Typical differences to look for in the other work: continuous vs discrete design parameters,
gradient-based vs search-based optimisation, whether the controller is trained jointly with the
design, the number and kind of tasks, and whether designs were fabricated and tested on hardware.

---

## 7. Reproducing it

See [README.md](README.md) for installation. The main experiments:

```bash
.venv/bin/python -m scripts.search_designs          # evolution vs random search, 3 seeds (~13 min)
.venv/bin/python -m scripts.watch_spin results/best_evolved.json --mpc
.venv/bin/python -m scripts.train_rl --steps 3000000  # PPO (~22 min)
.venv/bin/python -m scripts.compare_rl_mpc
.venv/bin/python -m scripts.screw_vs_spin
```

`results/` is not in the repository; the scripts above create it.
