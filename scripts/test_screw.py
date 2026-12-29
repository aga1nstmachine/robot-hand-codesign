"""Check the nut-and-bolt physics by twisting the nut directly (no fingers).

Run from the project folder:
    .venv/bin/python -m scripts.test_screw
"""

import math

import mujoco

from handgen.hand import make_hand_xml
from handgen.objects import PITCH, THREAD_FRICTION

# A hand with no fingers: just palm, bolt and nut.
model = mujoco.MjModel.from_xml_string(make_hand_xml([], obj="nut"))
turn_dof = model.jnt_dofadr[model.joint("nut_turn").id]


def twist(torque, seconds=1.0):
    """Push the nut's turn joint with a constant torque (N·m), report what happened."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    angle0, height0 = data.sensor("nut_angle").data[0], data.sensor("nut_height").data[0]
    while data.time < seconds:
        data.qfrc_applied[turn_dof] = torque   # an external twist on just that joint
        mujoco.mj_step(model, data)
    turns = (data.sensor("nut_angle").data[0] - angle0) / (2 * math.pi)
    moved_mm = (data.sensor("nut_height").data[0] - height0) * 1000
    per_turn = f"{moved_mm / turns:+.2f} mm per turn" if abs(turns) > 0.01 else "-"
    print(f"torque {torque:+.4f} N·m: turned {turns:+.3f} turns, moved {moved_mm:+.2f} mm  ({per_turn})")


print(f"thread friction {THREAD_FRICTION} N·m, pitch {PITCH * 1000:.0f} mm per turn\n")
twist(0.0)     # no twist: gravity alone should NOT screw it down (thread friction self-locks)
twist(-0.002)  # weaker than the friction: should not move
twist(-0.01)   # clockwise (negative): should turn and move DOWN by ~2 mm per turn
twist(+0.01)   # counter-clockwise: should move UP
