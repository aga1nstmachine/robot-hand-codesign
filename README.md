# Robot Hand Co-Design

A grammar generates robot hand designs, MuJoCo simulates each one, a controller (sampling-based
MPC or a PPO policy) tries to spin a cube or screw a nut with it, and an evolutionary search keeps
the best hands. Inspired by RoboGrammar (Zhao et al., SIGGRAPH Asia 2020).

- **[PROCESS.md](PROCESS.md)**: how it was built, step by step, with results, lessons and limitations
- **[notes/](notes/)**: detailed notes for each of the 11 sessions
- Project page with video: https://www.shahriar-iqbal.com/#robot-hand-codesign

## Layout

| Folder / file | What it holds |
|---|---|
| `handgen/grammar.py` | the hand grammar: rules, random designs, choice lists |
| `handgen/mjcf.py`, `finger.py`, `hand.py` | builds MuJoCo XML for fingers and hands |
| `handgen/objects.py` | the cube, and the nut on a bolt |
| `handgen/evaluate.py` | the spin task and its rules (flat, on palm) |
| `handgen/screw.py` | the screw task |
| `handgen/mpc.py` | predictive sampling MPC controller |
| `handgen/search.py` | random search and evolution |
| `handgen/rl_env.py` | Gymnasium environment for PPO |
| `scripts/` | small programs to run experiments, view hands and render videos |
| `notes/` | the learning log |

## Install (Linux)

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

## Try it

```bash
.venv/bin/python -m scripts.grammar_demo                  # derive hands from the grammar
.venv/bin/python -m scripts.watch_spin human_like_5 --mpc # watch a hand spin the cube
.venv/bin/python -m scripts.search_designs                # evolution vs random search
MUJOCO_GL=egl .venv/bin/python -m scripts.render_snapshots  # save pictures and videos to media/
```

Run every command from the project folder.
