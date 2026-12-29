"""Build MuJoCo XML for a whole hand: a palm with several fingers on it.

The palm faces UP, like holding something on your open hand.
Fingers stand on the palm's top face and curl inward over it.
An object sits on the palm: a free cube (spin task) or a nut on a bolt (screw task).
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

from handgen.mjcf import add_finger, new_scene, to_text
from handgen.objects import CUBE_HALF, add_cube, add_nut  # noqa: F401 (CUBE_HALF re-exported)

PALM_HALF = (0.05, 0.05, 0.01)  # palm is 10 x 10 x 2 cm (MuJoCo uses half sizes)
PALM_HEIGHT = 0.06              # height of the palm's center above the floor


@dataclass
class FingerSpec:
    """The design of one finger: where it sits on the palm and how it's built."""
    x: float        # position on the palm's top face, meters from the palm center
    y: float
    yaw: float      # direction it curls toward, degrees (0 = +x, 180 = -x)
    lengths: list   # segment lengths from base to tip, meters


def make_hand_xml(fingers, obj="cube"):
    """Return MJCF text for a palm carrying the given list of FingerSpec.

    obj: "cube" (spin task), "nut" (screw task) or None (just the hand).
    """
    root, world, actuators = new_scene(f"hand_{len(fingers)}_fingers")

    # --- Palm: no joint, so it's fixed in place. A pedestal holds it up (just for looks). ---
    hx, hy, hz = PALM_HALF
    palm = ET.SubElement(world, "body", name="palm", pos=f"0 0 {PALM_HEIGHT}")
    ET.SubElement(palm, "geom", type="box", size=f"{hx} {hy} {hz}", rgba="0.3 0.3 0.3 1")
    ET.SubElement(palm, "geom", type="cylinder", size="0.015",
                  fromto=f"0 0 {-PALM_HEIGHT}  0 0 {-hz}", rgba="0.5 0.5 0.5 1")

    # --- Fingers: each one is a chain attached to the palm's top face (z = hz). ---
    for i, f in enumerate(fingers):
        # First joint may bend slightly backward (-20) to open wider; others 0..90.
        ranges = [(-20, 90)] + [(0, 90)] * (len(f.lengths) - 1)
        add_finger(palm, actuators, f"f{i}", f.lengths, ranges,
                   pos=(f.x, f.y, hz), yaw=f.yaw)

    # --- The object to manipulate (see objects.py) ---
    if obj == "cube":
        add_cube(root, world, palm_top=PALM_HEIGHT + hz)
    elif obj == "nut":
        add_nut(root, world, palm, palm_top_local=hz, palm_top_world=PALM_HEIGHT + hz)
    elif obj is not None:
        raise ValueError(f"unknown object: {obj}")

    return to_text(root)
