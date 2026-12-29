# Session 10 — Reinforcement learning (2026-12-29)

## The big idea
MPC *plans* every 0.05 s by imagining futures (expensive, partly luck). RL *practices*
thousands of episodes and learns a **policy**: a neural network mapping "what I see" → "what I do".

| RL word | In our project |
|---|---|
| agent / policy | MLP with two hidden layers of 128 neurons |
| observation (48 numbers) | finger angles + speeds, cube offset, spin, orientation (3 axes), last action |
| action (11 numbers) | a target for each motor, in −1..1, mapped to its angle range |
| reward | spin gained in that 0.05 s (radians; flat + on palm only), −1 if the cube is dropped |
| episode | 60 decisions = 3 s, same rules as MPC (we reuse `SpinTask`) |
| algorithm | **PPO** from Stable-Baselines3 |

## Setup
- PyTorch **CPU** build (~220 MB): for a small network, RL time is spent simulating physics, not on
  the network, so the GPU wouldn't help yet. (The GPU becomes useful with GPU physics, MuJoCo MJX.)
- `gymnasium` (the standard environment interface) + `stable-baselines3` (PPO).
- `requirements.txt` updated; install torch first from the CPU index URL.

## Test the environment before training (`scripts/test_rl_env.py`)
- `check_env`: OK (follows the Gymnasium rules)
- random actions: mean score ~0.06 → the "no skill" baseline
- speed: ~800 decisions/s on one core; ~2,300/s with 8 parallel environments

## Training (`scripts/train_rl.py`, 3M decisions, 21.7 min, 8 CPU processes)
`ep_rew_mean` (radians per episode; 2π = one turn): −0.22 → 0.45 (200k) → 1.25 (1.5M) → **2.01** (3M),
still rising at the end. `std` (exploration noise) fell from 1.0 to 0.37.

## RL vs MPC on the same 10 random starts (`scripts/compare_rl_mpc.py`)
| | RL (deterministic) | MPC |
|---|---|---|
| mean score | 0.37 | **0.64** |
| better on | 1 / 10 starts | 9 / 10 |
| worst / best | **0.23** / 0.51 | 0.00 / **0.99** |
| compute per episode | **0.08 s, 1 core** | 0.58 s, 8 threads (~50× more CPU work) |

**Honest summary:** after 22 minutes of training, RL is *worse on average* than MPC, but it is
more consistent, ~50× cheaper to run, and was still improving when training stopped.
(Correction, session 11: "never 0" held only on these 10 starts. Watching ~90 more random
starts in the viewer, RL scored between 0.07 and 0.64, and 0.000 once.)
MPC is stronger but expensive and occasionally fails completely.

## Why RL might still win with more work (next steps)
- Train longer (it hadn't plateaued) — e.g. 10M+ decisions.
- Normalize observations/rewards (SB3's `VecNormalize`).
- Reward shaping: e.g. reward finger–cube contact early in training.
- GPU physics (MJX) for 100× more practice in the same time — this is where your RTX 4060 helps.

## What we built
| File | What it does |
|---|---|
| `handgen/rl_env.py` | `SpinEnv` (Gymnasium env wrapping `SpinTask`), `HeldAction`, `randomize_cube_start()` |
| `scripts/test_rl_env.py` | env checker, random baseline, speed |
| `scripts/train_rl.py` | PPO with 8 parallel environments; saves `results/ppo_champion.zip` |
| `scripts/compare_rl_mpc.py` | same-start comparison; `--watch` plays the policy in the viewer |

## Key concepts
- **reset / step**: the two functions every RL environment has.
- **Domain randomization**: random cube offset + rotation each episode, so the policy can't memorize one start.
- **Exploration vs. exploitation**: training adds noise (`std`); evaluation uses `deterministic=True`.
- **Parallel environments**: 8 processes gather experience at once (`SubprocVecEnv`).
- **Test the environment first**: a bug there wastes hours of training.

## Commands
```bash
.venv/bin/python -m scripts.test_rl_env
.venv/bin/python -m scripts.train_rl --steps 3000000
.venv/bin/python -m scripts.compare_rl_mpc
.venv/bin/python -m scripts.compare_rl_mpc --watch
```

## Can I explain it?
- What's the difference between how MPC and RL decide what to do?
- Why are actions in −1..1 instead of radians?
- Why does the training score (`ep_rew_mean`) differ from the deterministic evaluation score?
- Why is RL ~50× cheaper to run than MPC once trained?

## Exercises
1. Train for 6M steps (`--steps 6000000`, ~45 min). Does RL beat MPC?
2. Set `randomize_start=False` in training. Is the policy better on the fixed start but worse on random ones?
3. Change `net_arch` to `[64, 64]` or `[256, 256]`. Faster? Better?
