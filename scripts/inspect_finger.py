"""Print a short report about the House of Dextra finger model."""

import mujoco
import numpy as np                                        # NEW

path = "third_party/house_of_dextra/finger_only.xml"
model = mujoco.MjModel.from_xml_path(path)

print("Joints:", model.njnt)
print("Motors:", model.nu)
print("Bodies:", model.nbody)

print()                                                   # NEW
print("JOINTS")                                           # NEW
for i in range(model.njnt):                               # NEW
    name = model.joint(i).name                            # NEW
    low, high = np.degrees(model.jnt_range[i])            # NEW
    print(f"  {name:22s} {low:6.1f} to {high:5.1f} deg")  # NEW

print()
print("MOTORS")
for i in range(model.nu):
    name = model.actuator(i).name
    joint_id = model.actuator_trnid[i][0]
    joint_name = model.joint(joint_id).name
    low, high = model.actuator_forcerange[i]
    print(f"  {name:22s} drives {joint_name:22s} force limit {high:.1f}")

print()
print("BODIES")
for i in range(model.nbody):
    name = model.body(i).name
    grams = model.body_mass[i] * 1000
    print(f"  {name:22s} {grams:6.1f} g")

total = model.body_mass.sum() * 1000
print(f"  {'TOTAL':22s} {total:6.1f} g")