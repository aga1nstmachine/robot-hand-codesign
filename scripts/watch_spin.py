"""Watch a saved design do the spin task in the viewer, in real time, on repeat.

Run from the project folder (after scripts.score_hands has saved a design):
    .venv/bin/python -m scripts.watch_spin
    .venv/bin/python -m scripts.watch_spin results/best_random.json
"""

import json
import sys
import time

import mujoco
import mujoco.viewer

from handgen.evaluate import EPISODE_SECONDS, SpinTask
from handgen.grammar import derive, to_finger_specs


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/best_random.json"
    saved = json.loads(open(path).read())

    # The saved choices are enough to rebuild the exact same hand.
    fingers = to_finger_specs(derive(saved["choices"]))
    print(f"Design: {saved['summary']}  (saved score {saved['score']:.3f})")

    task = SpinTask(fingers)

    # launch_passive: the viewer only DRAWS; our loop below runs the physics and controller.
    with mujoco.viewer.launch_passive(task.model, task.data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            task.step()
            viewer.sync()  # show the new state

            if task.data.time >= EPISODE_SECONDS:
                r = task.result()
                print(f"episode done: score {r.score:.3f}, turns {r.turns:+.3f}, dropped {r.dropped}")
                task.reset()

            # Wait so 1 simulated second takes 1 real second.
            leftover = task.model.opt.timestep - (time.time() - step_start)
            if leftover > 0:
                time.sleep(leftover)


if __name__ == "__main__":
    main()
