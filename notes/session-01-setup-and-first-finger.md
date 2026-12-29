# Session 1 — Setup and the first finger (2026-12-29)

## Goal of the whole project
Generate many robot-hand designs with a **grammar** (idea from RoboGrammar, Allan Zhao et al., 2020),
test each one in **MuJoCo** on spinning, flipping and screwing objects, and keep the best designs.

## What we did today
1. Installed system tools: `python3.14-venv` and `git` (with `sudo apt update` first — a stale
   package list caused `404 Not Found` errors).
2. Created the project layout:
   | Folder | Purpose |
   |---|---|
   | `handgen/` | our Python package (grammar + MJCF generator, coming next) |
   | `models/` | `.xml` robot/object files for MuJoCo |
   | `scripts/` | small programs we run directly |
   | `notes/` | this learning log |
3. Made a **virtual environment** (`.venv`) and installed `mujoco` (4.2.0) and `numpy` into it.
4. Wrote `models/finger.xml` — one finger with 3 segments, 3 hinge joints, 3 position motors.
5. Wrote `scripts/view_model.py` — loads any model and opens the viewer.

## Key concepts
- **Virtual environment**: a private package folder per project. Run things with `.venv/bin/python`.
- **MJCF**: MuJoCo's XML robot format.
  - `<body>` = a rigid part. **Nesting bodies = attaching them.** The nesting is the robot's chain.
  - `<geom>` = the shape used for collision and drawing (we used capsules).
  - `<joint>` = how a body moves relative to its parent (hinge = rotate about one axis).
  - `<actuator>` = a motor. A `position` actuator is a servo: give a target angle, it moves there.
- **MjModel vs MjData**: the model is the fixed description; the data is the changing state
  (angles, speeds) that `mj_step` advances by one timestep (2 ms here).

## Commands to remember
```bash
sudo apt update                                         # refresh package list (fixes 404s)
python3 -m venv .venv                                   # create the environment
.venv/bin/pip install mujoco numpy                      # install into it
.venv/bin/python scripts/view_model.py models/finger.xml   # view a model
```

## Can I explain it?
- Why do nested `<body>` tags form a finger?
- What would you change to make the fingertip longer? To add a 4th segment?
- What's the difference between a joint's `range` and an actuator's `kp`?

## Next session
Write Python code in `handgen/` that **generates** this XML instead of writing it by hand —
the first step toward a grammar that builds whole hands.
