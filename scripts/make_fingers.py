"""Generate a few different fingers from data, save them, and check MuJoCo loads them.

Run from the project folder with -m (so Python can find the handgen package):
    .venv/bin/python -m scripts.make_fingers
"""

from pathlib import Path

import mujoco

from handgen.finger import make_finger_xml

# Each design is just a name and a list of segment lengths (meters).
# Changing a design = changing a list. No XML editing needed.
designs = {
    "finger_like_session1": [0.05, 0.035, 0.025],
    "finger_4_segments":    [0.04, 0.03, 0.025, 0.02],
    "finger_2_long":        [0.07, 0.05],
}

out_dir = Path("models/generated")
out_dir.mkdir(parents=True, exist_ok=True)  # create the folder if it isn't there

for name, lengths in designs.items():
    xml = make_finger_xml(lengths)

    path = out_dir / f"{name}.xml"
    path.write_text(xml)

    # The real test: if MuJoCo can build a model from it, the XML is valid.
    model = mujoco.MjModel.from_xml_string(xml)
    total_cm = sum(lengths) * 100
    print(f"{name:22s} {model.njnt} joints, {model.nu} motors, "
          f"{total_cm:.1f} cm long  ->  {path}")
