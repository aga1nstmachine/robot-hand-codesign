"""Shared building blocks for writing MuJoCo XML (MJCF).

Both finger.py and hand.py use these, so the code lives here once.
"""

import xml.etree.ElementTree as ET

RADIUS = 0.008  # every finger segment is a capsule with an 8 mm radius

# Strongest twist any finger motor can make (N·m), roughly a hobby micro servo.
# The controller can ask for more; MuJoCo clamps the motor's torque to this range.
MOTOR_TORQUE_LIMIT = 0.1

# Contact softness, used by every shape (see session 9 notes).
# solref = (timeconst, dampratio): smaller timeconst = firmer contacts.
#   Keep timeconst >= 2 x timestep (2 x 0.002 s) or the simulation can become unstable.
# solimp = how strongly a contact resists, depending on how deep the overlap is.
CONTACT_SOLREF = (0.005, 1.0)                # firmer than MuJoCo's default (0.02, 1.0)
CONTACT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2)  # MuJoCo's default


def new_scene(model_name):
    """Create the parts every model shares: settings, defaults, light, floor.

    Returns three elements to add things to:
      root      - the whole <mujoco> document
      world     - <worldbody>, where bodies go
      actuators - <actuator>, where motors go
    """
    root = ET.Element("mujoco", model=model_name)
    ET.SubElement(root, "compiler", angle="degree")
    ET.SubElement(root, "option", gravity="0 0 -9.81", timestep="0.002")

    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", type="hinge", axis="0 1 0", damping="0.05")
    ET.SubElement(default, "geom", type="capsule", size=str(RADIUS), rgba="0.85 0.6 0.4 1",
                  solref=" ".join(map(str, CONTACT_SOLREF)),
                  solimp=" ".join(map(str, CONTACT_SOLIMP)))

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane",
                  size="0.3 0.3 0.01", rgba="0.9 0.9 0.9 1")

    actuators = ET.SubElement(root, "actuator")
    return root, world, actuators


def add_finger(parent, actuators, name, segment_lengths, joint_ranges=None,
               pos=(0, 0, 0), yaw=0):
    """Attach one finger (a chain of segments) to the `parent` body.

    name:      prefix for all of this finger's parts, e.g. "f0" gives
               f0_seg0, f0_joint0, f0_motor0... (names must be unique in a model)
    pos:       where the finger's base sits, in the parent's coordinates (x, y, z)
    yaw:       direction the finger curls toward, degrees around z (0 = +x)
    """
    n = len(segment_lengths)
    if joint_ranges is None:
        joint_ranges = [(0, 90)] * n
    if len(joint_ranges) != n:
        raise ValueError("need exactly one joint range per segment")

    attach = f"{pos[0]} {pos[1]} {pos[2]}"  # where the next segment attaches

    for i, length in enumerate(segment_lengths):
        lo, hi = joint_ranges[i]

        attrs = {"name": f"{name}_seg{i}", "pos": attach}
        if i == 0:
            # Rotate only the FIRST segment; the rest are inside it, so they turn too.
            # The hinge axis turns with it, which changes the curling direction.
            attrs["euler"] = f"0 0 {yaw}"
        body = ET.SubElement(parent, "body", attrs)

        ET.SubElement(body, "joint", name=f"{name}_joint{i}", range=f"{lo} {hi}")
        ET.SubElement(body, "geom", fromto=f"0 0 0  0 0 {length}")
        limit = MOTOR_TORQUE_LIMIT
        ET.SubElement(actuators, "position", name=f"{name}_motor{i}",
                      joint=f"{name}_joint{i}", kp="0.3", inheritrange="1",
                      forcelimited="true", forcerange=f"{-limit} {limit}")

        # Walk down the chain: next segment goes inside this one, at its far end.
        parent = body
        attach = f"0 0 {length}"


def to_text(root):
    """Turn the finished XML tree into a nicely indented string."""
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
