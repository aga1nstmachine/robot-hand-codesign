"""Generate a few example hands, save them, and check MuJoCo loads them.

Run from the project folder:
    .venv/bin/python -m scripts.make_hands
"""

import math
from pathlib import Path

import mujoco

from handgen.hand import FingerSpec, make_hand_xml


def fingers_in_a_circle(n, radius, lengths):
    """Place n identical fingers evenly around the palm center, all curling inward.

    A finger at angle theta sits at (r*cos(theta), r*sin(theta)).
    To curl toward the center it must point the opposite way: yaw = theta + 180.
    """
    fingers = []
    for k in range(n):
        theta = 360 * k / n
        x = radius * math.cos(math.radians(theta))
        y = radius * math.sin(math.radians(theta))
        fingers.append(FingerSpec(x=x, y=y, yaw=theta + 180, lengths=lengths))
    return fingers


designs = {
    # Two fingers facing each other: the simplest gripper.
    "gripper_2": [
        FingerSpec(x=-0.035, y=0, yaw=0,   lengths=[0.05, 0.035, 0.025]),
        FingerSpec(x=+0.035, y=0, yaw=180, lengths=[0.05, 0.035, 0.025]),
    ],

    # Three fingers around a circle, made by a rule instead of typed by hand.
    "circle_3": fingers_in_a_circle(3, radius=0.035, lengths=[0.045, 0.03, 0.02]),

    # Human-like: four fingers in a row on one side, a shorter thumb opposite.
    "human_like_5": [
        FingerSpec(x=-0.04, y=-0.03, yaw=0, lengths=[0.045, 0.03, 0.02]),
        FingerSpec(x=-0.04, y=-0.01, yaw=0, lengths=[0.05, 0.035, 0.02]),
        FingerSpec(x=-0.04, y=+0.01, yaw=0, lengths=[0.048, 0.032, 0.02]),
        FingerSpec(x=-0.04, y=+0.03, yaw=0, lengths=[0.04, 0.025, 0.018]),
        FingerSpec(x=+0.04, y=0, yaw=180, lengths=[0.04, 0.03]),  # thumb: 2 segments
    ],
}

def main():
    out_dir = Path("models/generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, fingers in designs.items():
        xml = make_hand_xml(fingers)
        path = out_dir / f"{name}.xml"
        path.write_text(xml)

        model = mujoco.MjModel.from_xml_string(xml)  # fails loudly if the XML is invalid
        print(f"{name:14s} {len(fingers)} fingers, {model.nu:2d} motors  ->  {path}")


# Runs only when this file is run directly, so other scripts can import `designs`.
if __name__ == "__main__":
    main()
