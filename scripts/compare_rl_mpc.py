"""Compare the trained RL policy with MPC on the SAME 10 starting positions.

Run from the project folder (after scripts.train_rl):
    .venv/bin/python -m scripts.compare_rl_mpc          # comparison table
    .venv/bin/python -m scripts.compare_rl_mpc --watch  # watch the RL policy in the viewer
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from handgen.evaluate import EPISODE_SECONDS, SpinTask
from handgen.mpc import PredictiveSampler
from handgen.rl_env import SpinEnv, randomize_cube_start
from scripts.watch_spin import load_design

DESIGN = "results/best_evolved.json"
POLICY = "results/ppo_champion.zip"
NUM_STARTS = 10


def rl_episode(policy, env, start_seed):
    """One episode with the trained policy. deterministic=True: no exploration noise."""
    obs, _ = env.reset(seed=start_seed)
    done = False
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info["score"]


def mpc_episode(fingers, start_seed):
    """One MPC episode from the same start as rl_episode(start_seed)."""
    task = SpinTask(fingers, PredictiveSampler, seed=start_seed)
    randomize_cube_start(task, np.random.default_rng(start_seed))
    while task.data.time < EPISODE_SECONDS and not task.dropped:
        task.step()
    return task.result().score


def watch(policy, env):
    """Play the policy in real time, a new random start every episode."""
    obs, _ = env.reset(seed=0)
    episode = 0
    with mujoco.viewer.launch_passive(env.task.model, env.task.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            viewer.sync()
            if terminated or truncated:
                print(f"episode {episode}: score {info['score']:.3f}")
                episode += 1
                obs, _ = env.reset(seed=episode)
            # One decision covers 0.05 s of simulated time: wait so it plays in real time.
            leftover = 0.05 - (time.time() - step_start)
            if leftover > 0:
                time.sleep(leftover)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    fingers = load_design(DESIGN)
    policy = PPO.load(POLICY, device="cpu")
    env = SpinEnv(fingers)  # randomized starts, chosen by the seed passed to reset()

    if args.watch:
        watch(policy, env)
        return

    print(f"{'start':>5s} {'RL':>7s} {'MPC':>7s}")
    rl, mpc = [], []
    for s in range(NUM_STARTS):
        rl.append(rl_episode(policy, env, s))
        mpc.append(mpc_episode(fingers, s))
        print(f"{s:5d} {rl[-1]:7.3f} {mpc[-1]:7.3f}", flush=True)
    print(f"\nmean  {np.mean(rl):7.3f} {np.mean(mpc):7.3f}")
    print(f"RL better on {sum(r > m for r, m in zip(rl, mpc))} of {NUM_STARTS} starts")


if __name__ == "__main__":
    main()
