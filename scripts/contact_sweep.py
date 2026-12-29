"""Try several contact stiffness settings and compare overlap, score and speed.

Run from the project folder (about half a minute):
    .venv/bin/python -m scripts.contact_sweep
"""

import time

import numpy as np

import handgen.mjcf as mjcf
from handgen.evaluate import EPISODE_SECONDS, SpinTask, cube_overlap_mm
from handgen.mpc import PredictiveSampler
from scripts.watch_spin import load_design

DESIGNS = ["human_like_5", "results/best_evolved.json"]

# (label, solref, solimp) - the first row is MuJoCo's default.
SETTINGS = [
    ("default",        (0.02, 1.0),  (0.9, 0.95, 0.001, 0.5, 2)),
    ("timeconst 0.01", (0.01, 1.0),  (0.9, 0.95, 0.001, 0.5, 2)),
    ("timeconst 0.005", (0.005, 1.0), (0.9, 0.95, 0.001, 0.5, 2)),
    ("firm solimp",    (0.02, 1.0),  (0.95, 0.99, 0.001, 0.5, 2)),
    ("both firm",      (0.005, 1.0), (0.95, 0.99, 0.001, 0.5, 2)),
]


def run_episode(fingers):
    """One MPC episode; returns score, deepest and average overlap, and seconds taken."""
    start = time.time()
    task = SpinTask(fingers, PredictiveSampler)
    overlaps = []
    while task.data.time < EPISODE_SECONDS and not task.dropped:
        task.step()
        overlaps.append(cube_overlap_mm(task.model, task.data))
    touching = [o for o in overlaps if o > 0] or [0.0]
    unstable = task.data.warning.number.sum() > 0  # MuJoCo counts problems it hit
    return task.result().score, max(overlaps), np.mean(touching), time.time() - start, unstable


def main():
    for design in DESIGNS:
        fingers = load_design(design)
        print(f"\n=== {design} ===")
        print(f"{'setting':17s} {'score':>6s} {'max overlap':>12s} {'avg overlap':>12s} "
              f"{'time':>6s} {'warnings':>9s}")
        for label, solref, solimp in SETTINGS:
            # Change the module's settings; every hand built after this uses them.
            mjcf.CONTACT_SOLREF, mjcf.CONTACT_SOLIMP = solref, solimp
            score, worst, avg, secs, unstable = run_episode(fingers)
            print(f"{label:17s} {score:6.3f} {worst:9.2f} mm {avg:9.2f} mm {secs:5.1f}s "
                  f"{'YES' if unstable else 'no':>9s}")


if __name__ == "__main__":
    main()
