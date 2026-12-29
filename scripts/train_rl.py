"""Train a PPO policy to spin the cube with one hand design.

Run from the project folder (a few minutes):
    .venv/bin/python -m scripts.train_rl
    .venv/bin/python -m scripts.train_rl --steps 2000000

While it runs, watch `ep_rew_mean` in the printed tables: average reward per episode.
"""

import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from handgen.rl_env import SpinEnv
from scripts.watch_spin import load_design

DESIGN = "results/best_evolved.json"
SAVE_PATH = Path("results/ppo_champion")
NUM_ENVS = 8  # one environment copy per CPU core, collecting experience in parallel


def make_env():
    # A top-level function (not a lambda) so it can be sent to the worker processes.
    return SpinEnv(load_design(DESIGN))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000_000, help="total decisions to practice")
    args = parser.parse_args()

    # 8 copies of the environment, each in its own process (SubprocVecEnv).
    vec_env = make_vec_env(make_env, n_envs=NUM_ENVS, seed=0, vec_env_cls=SubprocVecEnv)

    model = PPO(
        "MlpPolicy", vec_env,
        n_steps=512,        # decisions per environment before each update (512 x 8 = 4096)
        batch_size=512,     # the 4096 decisions are learned from in chunks of 512...
        n_epochs=10,        # ...going over them 10 times
        gamma=0.98,         # how much future reward counts (episodes are only 60 decisions)
        learning_rate=3e-4,
        policy_kwargs={"net_arch": [128, 128]},  # two hidden layers of 128 neurons
        seed=0,
        verbose=1,          # print a progress table after every update
        device="cpu",
    )

    start = time.time()
    model.learn(total_timesteps=args.steps)
    print(f"\nTrained {args.steps:,} decisions in {(time.time() - start) / 60:.1f} min")

    SAVE_PATH.parent.mkdir(exist_ok=True)
    model.save(SAVE_PATH)
    print(f"Saved policy to {SAVE_PATH}.zip")
    vec_env.close()


if __name__ == "__main__":
    main()
