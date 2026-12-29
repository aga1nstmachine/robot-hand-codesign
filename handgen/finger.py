"""Build MuJoCo XML (MJCF) for one finger standing on a fixed base.

The real work now happens in mjcf.py (shared with hand.py).
This file just puts one finger on a base block.
"""

import xml.etree.ElementTree as ET

from handgen.mjcf import add_finger, new_scene, to_text

BASE_HALF_SIZE = 0.02  # the base is a 4 cm cube; MuJoCo box sizes are HALF sizes


def make_finger_xml(segment_lengths, joint_ranges=None):
    """Return the MJCF text (a string) for one finger.

    segment_lengths: lengths in meters, from base to tip, e.g. [0.05, 0.035, 0.025]
    joint_ranges:    (min_deg, max_deg) for each joint; defaults to (0, 90) for all
    """
    root, world, actuators = new_scene(f"finger_{len(segment_lengths)}_segments")

    # A base with no joint is welded to the world.
    base = ET.SubElement(world, "body", name="base", pos=f"0 0 {BASE_HALF_SIZE}")
    s = BASE_HALF_SIZE
    ET.SubElement(base, "geom", type="box", size=f"{s} {s} {s}", rgba="0.3 0.3 0.3 1")

    # The finger stands on the base's top face.
    add_finger(base, actuators, "f0", segment_lengths, joint_ranges,
               pos=(0, 0, BASE_HALF_SIZE))

    return to_text(root)
