"""Build MuJoCo XML for a whole hand: a palm with several fingers on it.

The palm faces UP, like holding something on your open hand.
Fingers stand on the palm's top face and curl inward over it.
Optionally a small cube rests on the palm, ready to be manipulated.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

from handgen.mjcf import add_finger, new_scene, to_text

PALM_HALF = (0.05, 0.05, 0.01)  # palm is 10 x 10 x 2 cm (MuJoCo uses half sizes)
PALM_HEIGHT = 0.06              # height of the palm's center above the floor
CUBE_HALF = 0.015               # the test cube is 3 cm on each side


@dataclass
class FingerSpec:
    """The design of one finger: where it sits on the palm and how it's built."""
    x: float        # position on the palm's top face, meters from the palm center
    y: float
    yaw: float      # direction it curls toward, degrees (0 = +x, 180 = -x)
    lengths: list   # segment lengths from base to tip, meters


def make_hand_xml(fingers, with_cube=True):
    """Return MJCF text for a palm carrying the given list of FingerSpec."""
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

    # --- A free cube on the palm: the object our hands will later spin and flip. ---
    if with_cube:
        cube_z = PALM_HEIGHT + hz + CUBE_HALF + 0.005  # just above the palm; it drops on
        cube = ET.SubElement(world, "body", name="cube", pos=f"0 0 {cube_z}")
        ET.SubElement(cube, "freejoint")  # 6 degrees of freedom: moves and rotates freely
        c = CUBE_HALF
        ET.SubElement(cube, "geom", type="box", size=f"{c} {c} {c}", rgba="0.2 0.4 0.9 1")

        # Sensors: MuJoCo measures these for us every step, in WORLD coordinates.
        sensors = ET.SubElement(root, "sensor")
        ET.SubElement(sensors, "framepos", name="cube_pos", objtype="body", objname="cube")
        ET.SubElement(sensors, "frameangvel", name="cube_angvel", objtype="body", objname="cube")
        # The cube's own x, y, z axes as world-direction vectors. If any of them points
        # (almost) straight up, the cube is lying flat on a face.
        for axis in "xyz":
            ET.SubElement(sensors, f"frame{axis}axis", name=f"cube_{axis}axis",
                          objtype="body", objname="cube")

    return to_text(root)
