"""Build MuJoCo XML (MJCF) for one finger from a simple description.

Instead of writing XML by hand, we describe the finger as plain data
(a list of segment lengths) and let Python write the XML for us.

Later, a grammar will produce the description, and this code will
still be what turns a description into a robot MuJoCo can simulate.
"""

import xml.etree.ElementTree as ET

BASE_HALF_SIZE = 0.02  # the base is a 4 cm cube; MuJoCo box sizes are HALF sizes
RADIUS = 0.008         # every segment is a capsule with an 8 mm radius


def make_finger_xml(segment_lengths, joint_ranges=None):
    """Return the MJCF text (a string) for one finger.

    segment_lengths: lengths in meters, from base to tip, e.g. [0.05, 0.035, 0.025]
    joint_ranges:    (min_deg, max_deg) for each joint; defaults to (0, 90) for all
    """
    n = len(segment_lengths)
    if joint_ranges is None:
        joint_ranges = [(0, 90)] * n  # one (0, 90) pair per joint
    if len(joint_ranges) != n:
        raise ValueError("need exactly one joint range per segment")

    # --- The fixed parts: same for every finger (compare with models/finger.xml) ---
    root = ET.Element("mujoco", model=f"finger_{n}_segments")
    ET.SubElement(root, "compiler", angle="degree")
    ET.SubElement(root, "option", gravity="0 0 -9.81", timestep="0.002")

    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", type="hinge", axis="0 1 0", damping="0.05")
    ET.SubElement(default, "geom", type="capsule", size=str(RADIUS), rgba="0.85 0.6 0.4 1")

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane",
                  size="0.3 0.3 0.01", rgba="0.9 0.9 0.9 1")

    base = ET.SubElement(world, "body", name="base", pos=f"0 0 {BASE_HALF_SIZE}")
    s = BASE_HALF_SIZE
    ET.SubElement(base, "geom", type="box", size=f"{s} {s} {s}", rgba="0.3 0.3 0.3 1")

    actuators = ET.SubElement(root, "actuator")

    # --- The interesting part: build the chain of segments ---
    # Each new segment is created INSIDE the previous one (that's what attaches it).
    parent = base             # the first segment attaches to the base...
    attach_z = BASE_HALF_SIZE # ...on its top face

    for i, length in enumerate(segment_lengths):
        lo, hi = joint_ranges[i]

        body = ET.SubElement(parent, "body", name=f"segment{i}", pos=f"0 0 {attach_z}")
        ET.SubElement(body, "joint", name=f"joint{i}", range=f"{lo} {hi}")
        ET.SubElement(body, "geom", fromto=f"0 0 0  0 0 {length}")

        # One servo motor per joint (same as session 1, one shared strength for now).
        ET.SubElement(actuators, "position", name=f"motor{i}", joint=f"joint{i}",
                      kp="0.3", inheritrange="1")

        # Move along the chain: the next segment goes inside THIS one, at its far end.
        parent = body
        attach_z = length

    ET.indent(root)  # add line breaks and spaces so the XML is readable
    return ET.tostring(root, encoding="unicode")
