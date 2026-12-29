"""Run one episode and report how hard every motor works.

Run from the project folder (same design names/files as watch_spin):
    .venv/bin/python -m scripts.motor_report results/best_evolved.json --mpc
    .venv/bin/python -m scripts.motor_report human_like_5 --mpc
"""

import argparse

import numpy as np

from handgen.evaluate import EPISODE_SECONDS, SpinTask, WaveController, cube_overlap_mm
from handgen.hand import CUBE_HALF, PALM_HALF, PALM_HEIGHT
from handgen.mpc import PredictiveSampler
from scripts.watch_spin import load_design

REST_HEIGHT = PALM_HEIGHT + PALM_HALF[2] + CUBE_HALF  # cube center when resting flat


def main():
    parser = argparse.ArgumentParser(description="Measure motor torques during one episode.")
    parser.add_argument("design", nargs="?", default="results/best_evolved.json")
    parser.add_argument("--mpc", action="store_true", help="use the planning controller")
    args = parser.parse_args()

    fingers = load_design(args.design)
    controller = PredictiveSampler if args.mpc else WaveController
    task = SpinTask(fingers, controller)
    m, d = task.model, task.data

    torques = []   # one row per step: torque of every motor (N·m)
    heights = []   # cube center height per step
    overlaps = []  # deepest cube overlap per step (mm)
    while d.time < EPISODE_SECONDS and not task.dropped:
        task.step()
        torques.append(d.actuator_force.copy())  # .copy(): MuJoCo reuses the same array
        heights.append(d.sensor("cube_pos").data[2])
        overlaps.append(cube_overlap_mm(m, d))

    torques = np.abs(np.array(torques))  # we care about size, not direction
    print(f"Design {args.design}, controller {controller.__name__}, "
          f"score {task.result().score:.3f}\n")
    print(f"{'motor':10s} {'peak N·m':>9s} {'avg N·m':>8s}")
    for a in range(m.nu):
        print(f"{m.actuator(a).name:10s} {torques[:, a].max():9.3f} {torques[:, a].mean():8.3f}")

    sink_mm = (REST_HEIGHT - min(heights)) * 1000
    print(f"\nlargest torque of any motor: {torques.max():.3f} N·m")
    print(f"cube pressed into palm by up to {max(sink_mm, 0):.1f} mm "
          f"(0 = never pushed below its resting height)")
    print(f"deepest overlap of the cube with anything: {max(overlaps):.2f} mm "
          f"(average while touching {np.mean([o for o in overlaps if o > 0] or [0]):.2f} mm)")


if __name__ == "__main__":
    main()
