"""Check the RL environment BEFORE training: rules, speed, and a random-action baseline.

Run from the project folder:
    .venv/bin/python -m scripts.test_rl_env
"""

import time

import numpy as np
from stable_baselines3.common.env_checker import check_env

from handgen.rl_env import SpinEnv
from scripts.watch_spin import load_design

DESIGN = "results/best_evolved.json"


def main():
    env = SpinEnv(load_design(DESIGN), seed=0)

    # 1. Does it follow the Gymnasium rules? (raises an error if not)
    check_env(env)
    print("check_env: OK")
    print(f"observation size {env.observation_space.shape[0]}, actions {env.action_space.shape[0]}, "
          f"decisions per episode {round(3.0 / 0.05)}")

    # 2. Random actions: how fast, and what score does "no skill at all" get?
    scores, steps, start = [], 0, time.time()
    for episode in range(5):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            steps += 1
            done = terminated or truncated
        scores.append(info["score"])
    seconds = time.time() - start
    print(f"random actions: scores {np.round(scores, 3)} (mean {np.mean(scores):.3f})")
    print(f"speed: {steps / seconds:.0f} decisions per second on one CPU core")


if __name__ == "__main__":
    main()
