"""Objects a hand can manipulate: a free cube (spin task) and a nut on a bolt (screw task).

Each add_* function adds the object's bodies, joints and sensors to an MJCF document.
"""

import math
import xml.etree.ElementTree as ET

# --- Cube ---
CUBE_HALF = 0.015  # the cube is 3 cm on each side

# --- Nut and bolt ---
NUT_ACROSS_FLATS = 0.03    # 3 cm between opposite flat sides (the "wrench size")
NUT_HALF_HEIGHT = 0.0075   # the nut is 1.5 cm tall
BOLT_RADIUS = 0.006
BOLT_HEIGHT = 0.05         # bolt sticks 5 cm up from the palm
NUT_START = 0.03           # nut center starts 3 cm above the palm
PITCH = 0.002              # the nut moves 2 mm along the bolt per full turn
THREAD_FRICTION = 0.003    # N·m of friction resisting the nut's turning
THREAD_DAMPING = 0.0005    # N·m per (rad/s): speed-dependent resistance, like grease


def add_cube(root, world, palm_top):
    """A free cube resting on the palm, with sensors for position, spin and orientation."""
    cube_z = palm_top + CUBE_HALF + 0.005  # just above the palm; it drops on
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


def add_nut(root, world, palm, palm_top_local, palm_top_world):
    """A bolt fixed to the palm and a hexagonal nut that screws along it."""
    # Bolt: a cylinder that is part of the palm body, so it can't move.
    ET.SubElement(palm, "geom", type="cylinder", size=str(BOLT_RADIUS),
                  fromto=f"0 0 {palm_top_local}  0 0 {palm_top_local + BOLT_HEIGHT}",
                  rgba="0.6 0.6 0.65 1")

    # Nut shape: a hexagonal prism given as its 12 corner points (MuJoCo makes the solid).
    radius = NUT_ACROSS_FLATS / math.sqrt(3)  # center-to-corner distance of a hexagon
    corners = []
    for z in (-NUT_HALF_HEIGHT, NUT_HALF_HEIGHT):
        for k in range(6):
            a = math.radians(60 * k)
            corners += [radius * math.cos(a), radius * math.sin(a), z]
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", name="hex_nut", vertex=" ".join(f"{v:.5f}" for v in corners))

    nut = ET.SubElement(world, "body", name="nut", pos=f"0 0 {palm_top_world + NUT_START}")
    # Two joints: turn around the bolt, and slide along it. damping="0" overrides the
    # fingers' default joint damping; frictionloss is the thread's friction.
    lowest = NUT_HALF_HEIGHT - NUT_START                   # nut resting on the palm
    highest = BOLT_HEIGHT - NUT_HALF_HEIGHT - NUT_START    # nut at the top of the bolt
    ET.SubElement(nut, "joint", name="nut_slide", type="slide", axis="0 0 1",
                  range=f"{lowest} {highest}", damping="0")
    ET.SubElement(nut, "joint", name="nut_turn", type="hinge", axis="0 0 1",
                  damping=str(THREAD_DAMPING), frictionloss=str(THREAD_FRICTION),
                  solreffriction="0.005 1")  # firmer friction: less slow "creep" (session 11)
    ET.SubElement(nut, "geom", type="mesh", mesh="hex_nut", rgba="0.75 0.75 0.8 1")

    # The thread: turn = (2π / pitch) × slide. Turning clockwise (negative angle, seen
    # from above) moves the nut DOWN - a normal right-hand thread.
    # Written this way round on purpose: MuJoCo's equality constraints are soft, and
    # "slide = (pitch/2π) × turn" let gravity pull the nut straight down (test_screw.py
    # caught it). With turn as the output, the same error is large and gets corrected.
    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "joint", joint1="nut_turn", joint2="nut_slide",
                  polycoef=f"0 {2 * math.pi / PITCH} 0 0 0")

    # The nut's solid shape overlaps the bolt (a real nut has a hole), so they must not collide.
    contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="palm", body2="nut")

    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "jointpos", name="nut_angle", joint="nut_turn")
    ET.SubElement(sensors, "jointvel", name="nut_angvel", joint="nut_turn")
    ET.SubElement(sensors, "jointpos", name="nut_height", joint="nut_slide")
