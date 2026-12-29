"""Open any MJCF (.xml) model in the interactive MuJoCo viewer.

Usage (from the project folder):
    .venv/bin/python scripts/view_model.py models/finger.xml
"""

import sys

import mujoco
import mujoco.viewer

# sys.argv is the list of words typed after "python": [script name, model path].
if len(sys.argv) != 2:
    print("Usage: python scripts/view_model.py <path/to/model.xml>")
    sys.exit(1)

path = sys.argv[1]

# MjModel = the robot's description (fixed: shapes, joints, masses).
# MjData  = the robot's current state (changes every step: angles, speeds, forces).
model = mujoco.MjModel.from_xml_path(path)
data = mujoco.MjData(model)

print(f"Loaded {path}: {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators")

# Opens a window and runs the physics until you close it.
mujoco.viewer.launch(model, data)
