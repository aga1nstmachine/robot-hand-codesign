"""Watch a design do the spin task in the viewer, in real time, on repeat.

Run from the project folder. The design is either a hand-made name or a saved .json:
    .venv/bin/python -m scripts.watch_spin                          # best random, wave
    .venv/bin/python -m scripts.watch_spin human_like_5 --mpc       # hand-made, MPC
    .venv/bin/python -m scripts.watch_spin results/best_mpc.json --mpc
"""

import argparse
import json
import time

import mujoco
import mujoco.viewer

from handgen.evaluate import EPISODE_SECONDS, SpinTask, WaveController
from handgen.grammar import derive, to_finger_specs
from handgen.mpc import PredictiveSampler
from scripts.make_hands import designs as hand_made_designs


def load_design(name_or_path):
    """A hand-made design name, or a .json file with saved grammar choices."""
    if name_or_path in hand_made_designs:
        return hand_made_designs[name_or_path]
    saved = json.loads(open(name_or_path).read())
    if "tokens" in saved:  # a finished design (saved by search_designs)
        return to_finger_specs(saved["tokens"])
    return to_finger_specs(derive(saved["choices"]))  # choices rebuild the exact hand


def main():
    # argparse reads the words typed after the script name.
    parser = argparse.ArgumentParser(description="Watch a hand spin the cube.")
    parser.add_argument("design", nargs="?", default="results/best_random.json")
    parser.add_argument("--mpc", action="store_true", help="use the planning controller")
    args = parser.parse_args()

    fingers = load_design(args.design)
    controller = PredictiveSampler if args.mpc else WaveController
    print(f"Design: {args.design}, {len(fingers)} fingers, controller: {controller.__name__}")

    task = SpinTask(fingers, controller)

    # launch_passive: the viewer only DRAWS; our loop below runs the physics and controller.
    with mujoco.viewer.launch_passive(task.model, task.data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            task.step()
            viewer.sync()  # show the new state

            if task.data.time >= EPISODE_SECONDS or task.dropped:
                r = task.result()
                print(f"episode done: score {r.score:.3f}, turns {r.turns:+.3f}, dropped {r.dropped}")
                task.reset()

            # Wait so 1 simulated second takes 1 real second.
            leftover = task.model.opt.timestep - (time.time() - step_start)
            if leftover > 0:
                time.sleep(leftover)


if __name__ == "__main__":
    main()
