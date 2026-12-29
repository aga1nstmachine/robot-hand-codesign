# Session 2 — Python that writes the robot (2026-12-29)

## The big idea
Separate the **design** (plain data) from the **file** (MJCF XML):

```
grammar  ──►  design (data)  ──►  MJCF (XML)  ──►  MuJoCo simulation
(later)       (a list today)      (this session)    (session 1)
```

A finger is now described by a list of segment lengths, e.g. `[0.05, 0.035, 0.025]`.
A function turns that list into a full MuJoCo robot. To try a new design, change the list.

## What we built
| File | What it does |
|---|---|
| `handgen/finger.py` | `make_finger_xml(segment_lengths, joint_ranges=None)` → MJCF text |
| `scripts/make_fingers.py` | builds 3 example fingers, saves them to `models/generated/`, checks MuJoCo loads each |

## Key concepts
- **`xml.etree.ElementTree`**: Python's built-in XML library.
  `ET.SubElement(parent, "body", ...)` creates a `<body>` *inside* `parent`.
- **Walking the chain**: in the loop, after creating a segment we set
  `parent = body` (next segment goes inside this one) and `attach_z = length`
  (…at this segment's far end). Those two lines are the whole trick.
- **Validation by loading**: if `mujoco.MjModel.from_xml_string(xml)` succeeds, the XML is valid.
- **`python -m scripts.make_fingers`**: run as a module from the project folder so `import handgen` works.
- **Track code, not output**: `models/generated/` is in `.gitignore` because the script recreates it.

## Commands
```bash
.venv/bin/python -m scripts.make_fingers                                   # generate + check
.venv/bin/python scripts/view_model.py models/generated/finger_4_segments.xml  # view one
```

## Can I explain it?
- Why does a list of numbers become a nested XML structure? Which lines in the loop do that?
- What happens if `joint_ranges` has a different length than `segment_lengths`? Why check it?
- Why don't we commit `models/generated/`?

## Exercises
1. Add a 5-segment design to `designs` in `scripts/make_fingers.py` and view it.
2. Give the fingertip a different color (hint: in the loop, check whether `i == n - 1`).
3. Add a `radius` argument to `make_finger_xml` so each design can choose finger thickness.

## Next session
Go from **one finger** to **a hand**: a palm with several fingers attached at different places.
The design data grows from "a list of lengths" to "a list of fingers, each with a position and lengths".
