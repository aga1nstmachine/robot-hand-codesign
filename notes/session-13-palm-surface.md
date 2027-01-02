# Session 13: Designing the palm surface with code

**Question:** does a shaped palm help a robot hand turn a cube, compared with a flat palm, when the fingers stay the same?

You type every file yourself. Each step has the same parts: **equation, code, run, check, commit**. If your numbers match the check, go on. If they don't, stop and fix it first.

Tip: open this file in VS Code and press `Ctrl+Shift+V` to see the equations properly.

| Step | File | Lines | What it shows |
|---|---|---|---|
| 1 | `handgen/palm_surface.py` | 94 | Equations become a shape |
| 2 | `scripts/test_palm_math.py` | 20 | The shape is what we asked for |
| 3 | `scripts/plot_palms.py` | 24 | The five palms in 3D |
| 4 | `scripts/test_palm_physics.py` | 76 | Simulation agrees with hand calculation |
| 5 | `handgen/palm_hand.py` | 104 | Four CAD fingers on the palm |
| 6 | `handgen/palm_spin.py` | 81 | Two ways to move the fingers |
| 7 | `scripts/compare_palms.py` | 63 | The fair comparison |
| 8 | `scripts/film_palm.py` | 32 | Videos |

**Good stopping point: after step 4.** Steps 1 to 4 are a complete story on their own (equation, shape, physics check). Do steps 5 to 8 another night if it gets late.

---

## Step 0: Prepare

```bash
cd ~/robot-hand-codesign
```

(Use your own folder path if it's different.)

```bash
git pull
```

```bash
git switch -c palm-surface
```

```bash
.venv/bin/pip install scipy matplotlib pillow imageio imageio-ffmpeg
```

---

## Step 1: The palm surface

### Equations

**Finger mounts.** Slot $s$ is at angle $\theta = 10^\circ s$, at radius $R = 60$ mm:

$$\mathbf{b}_s = R\,(\cos\theta,\ \sin\theta)$$

**Bolt points.** Two per finger, $w = 38.1$ mm apart, where $\mathbf{t}$ is the sideways direction:

$$\mathbf{g}^{\pm}_s = \mathbf{b}_s \pm \tfrac{w}{2}\,\mathbf{t}, \qquad \mathbf{t} = (-\sin\theta,\ \cos\theta)$$

**Outline.** The palm edge is the convex hull of all bolt points and a centre square. SciPy gives each wall as $\mathbf{n}_i\cdot\mathbf{p} + o_i = 0$. Going out from the centre in direction $\mathbf{d}$, we stop at the first wall:

$$r(\mathbf{d}) = \min_{\mathbf{n}_i\cdot\mathbf{d} > 0} \frac{-o_i}{\mathbf{n}_i\cdot\mathbf{d}}$$

**Gaussian kernel.** A smooth hill that depends only on distance:

$$k(\mathbf{p},\mathbf{c}) = \exp\!\left(-\frac{\lVert\mathbf{p}-\mathbf{c}\rVert^2}{2\sigma^2}\right), \qquad \sigma = 30 \text{ mm}$$

**Surface height.** A sum of hills centred on the pins $\mathbf{c}_j$:

$$z(\mathbf{p}) = \sum_j w_j\,k(\mathbf{p},\mathbf{c}_j)$$

**Finding the weights.** We choose the height $h_i$ at every pin (and 0 at the edge), then solve:

$$(K + \varepsilon I)\,\mathbf{w} = \mathbf{h}, \qquad K_{ij} = k(\mathbf{c}_i,\mathbf{c}_j), \quad \varepsilon = 10^{-6}$$

**The wave.** For the 6 pins around the centre, where $\phi_i$ is the pin angle:

$$h_i = A\cos(\phi_i - \phi_\text{thumb}), \qquad A = 4 \text{ mm}$$

Along the line from thumb to fingers this gives one full wave: 0 at the edge, peak near the thumb, 0 at the centre, lowest point opposite, 0 at the edge.

### Type `handgen/palm_surface.py`

```python
"""Palm with a shaped top surface: a few heights in, a MuJoCo body out."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

SLOTS = [27, 5, 9, 13]     # thumb, then three fingers (1 slot = 10 degrees)
RADIUS = 0.06              # finger mounts to palm centre (m)
WIDTH = 0.0381             # distance between the two bolt points of a finger (m)
SQUARE = 0.0762            # side of the centre square (m)
THICKNESS = 0.0254         # palm thickness (m)
SIGMA = 0.03               # how wide each kernel spreads (m)
SIDES, RINGS = 12, 5       # how finely the surface is cut


def direction(degrees):
    a = np.radians(degrees)
    return np.array([np.cos(a), np.sin(a)])


def palm_points(slots):
    """Two bolt points beside every finger, plus a square in the middle."""
    points = []
    for slot in slots:
        out = direction(slot * 10)
        side = np.array([-out[1], out[0]])
        points += [RADIUS * out + side * WIDTH / 2, RADIUS * out - side * WIDTH / 2]
    h = SQUARE / 2
    return np.array(points + [[h, h], [h, -h], [-h, h], [-h, -h]])


def outline(slots):
    """Walk round the convex hull and return SIDES points on its edge."""
    walls = ConvexHull(palm_points(slots)).equations      # nx*x + ny*y + o = 0
    edge = []
    for k in range(SIDES):
        d = direction(k * 360 / SIDES)
        reach = [-o / (nx * d[0] + ny * d[1]) for nx, ny, o in walls
                 if nx * d[0] + ny * d[1] > 1e-9]
        edge.append(d * min(reach))                       # the first wall we hit
    return np.array(edge)


def kernel(a, b):
    """Gaussian hill between every point in a and every point in b."""
    gap2 = ((a[:, None] - b[None]) ** 2).sum(-1)
    return np.exp(-gap2 / (2 * SIGMA ** 2))


def make_height(edge, heights):
    """Smooth surface through 7 pins (centre + 6 around it), and 0 at the edge."""
    pins = np.vstack([[0, 0], edge[::SIDES // 6] * 0.5, edge])
    target = np.concatenate([heights, np.zeros(len(edge))])
    K = kernel(pins, pins) + 1e-6 * np.eye(len(pins))
    weights = np.linalg.solve(K, target)
    return lambda xy: kernel(np.atleast_2d(xy), pins) @ weights


def palm_shapes(thumb_deg):
    """The five palms to compare. Heights in metres: [centre, 6 around it]."""
    ring = np.ones(6)
    along = np.cos(np.radians(np.arange(6) * 60 - thumb_deg))   # +1 near the thumb
    return {
        "flat": np.zeros(7),
        "gentle": np.array([-6, *(-3 * ring)]) / 1000,
        "deep": np.array([-12, *(4 * ring)]) / 1000,
        "bump": np.array([0, *(-2 * ring)]) / 1000,
        "wave": np.array([0, *(4 * along)]) / 1000,
    }


def add_palm(parent, asset, slots, heights):
    """Cut the surface into triangles. Each one becomes a convex column."""
    edge = outline(slots)
    height = make_height(edge, heights)
    rings = [edge * k / RINGS for k in range(RINGS + 1)]
    tops = [np.column_stack([xy, height(xy)]) for xy in rings]
    tops[-1][:, 2] = 0
    palm = ET.SubElement(parent, "body", name="palm")
    count = 0
    for inner, outer in zip(tops, tops[1:]):
        for k in range(SIDES):
            j = (k + 1) % SIDES
            triangles = [(inner[k], outer[k], outer[j])]
            if inner is not tops[0]:
                triangles.append((inner[k], outer[j], inner[j]))
            for tri in triangles:
                column = [*tri, *[(x, y, -THICKNESS) for x, y, _ in tri]]
                ET.SubElement(asset, "mesh", name=f"palm{count}",
                              vertex=" ".join(f"{v:.6f}" for p in column for v in p))
                ET.SubElement(palm, "geom", type="mesh", mesh=f"palm{count}",
                              group="1", rgba="0.6 0.65 0.75 1")
                count += 1
    return palm
```

### Explain it
- *"I choose 7 heights. The kernel turns them into a smooth surface."*
- *"MuJoCo collides with convex shapes, and a bowl is not convex. So I cut the palm into triangular columns, which are."*


---

## Step 2: Check the maths

### Type `scripts/test_palm_math.py`

```python
"""Check the palm equations with numbers, before any physics."""
import numpy as np

from handgen.palm_surface import SLOTS, make_height, outline, palm_shapes

edge = outline(SLOTS)
print("palm size (mm):", np.round(np.ptp(edge, axis=0) * 1000, 1))

for name, heights in palm_shapes(thumb_deg=270).items():
    height = make_height(edge, heights)
    pins = np.vstack([[0, 0], edge[::2] * 0.5])
    pin_error = np.abs(height(pins) - heights).max() * 1000
    edge_error = np.abs(height(edge)).max() * 1000
    y = np.linspace(-0.058, 0.058, 117)                    # thumb side is negative y
    z = height(np.column_stack([0 * y, y])) * 1000
    print(f"{name:7s} highest {z.max():5.1f} mm at y={y[z.argmax()] * 1000:4.0f} | "
          f"lowest {z.min():5.1f} mm at y={y[z.argmin()] * 1000:4.0f} | "
          f"error at pins {pin_error:.3f} mm, at edge {edge_error:.3f} mm")
    assert pin_error < 0.1 and edge_error < 0.1
print("PASSED")
```

### Run

```bash
.venv/bin/python -m scripts.test_palm_math
```

### Check

```
palm size (mm): [104.9 120. ]
flat    highest   0.0 mm at y= -58 | lowest   0.0 mm at y= -58 | error at pins 0.000 mm, at edge 0.000 mm
gentle  highest  -0.1 mm at y= -58 | lowest  -6.0 mm at y=   1 | error at pins 0.000 mm, at edge 0.000 mm
deep    highest   5.6 mm at y= -40 | lowest -12.1 mm at y=   2 | error at pins 0.000 mm, at edge 0.000 mm
bump    highest   0.0 mm at y=   2 | lowest  -2.0 mm at y= -34 | error at pins 0.000 mm, at edge 0.000 mm
wave    highest   4.3 mm at y= -27 | lowest  -4.2 mm at y=  27 | error at pins 0.000 mm, at edge 0.000 mm
PASSED
```

The **wave** line proves the shape you asked for: peak at y = -27 mm (thumb side), lowest point at y = +27 mm (opposite side).

### Commit

```bash
git add handgen/palm_surface.py scripts/test_palm_math.py
```

```bash
git commit -m "Session 13: palm surface from Gaussian kernels, with maths test"
```

---

## Step 3: See the five palms

### Type `scripts/plot_palms.py`

```python
"""Draw the five palm surfaces. Heights are stretched 3x so you can see them."""
import matplotlib.pyplot as plt
import numpy as np

from handgen.palm_surface import SLOTS, make_height, outline, palm_shapes

edge = outline(SLOTS)
loop = np.vstack([edge, edge[:1]])
fig = plt.figure(figsize=(18, 4.5))
for i, (name, heights) in enumerate(palm_shapes(270).items()):
    height = make_height(edge, heights)
    xy = np.array([loop * s for s in np.linspace(0, 1, 25)])
    z = height(xy.reshape(-1, 2)).reshape(xy.shape[:2])
    ax = fig.add_subplot(1, 5, i + 1, projection="3d")
    ax.plot_surface(xy[..., 0] * 1000, xy[..., 1] * 1000, z * 1000, cmap="viridis",
                    vmin=-12, vmax=6)
    ax.set_zlim(-15, 15)
    ax.set_box_aspect((1, 1, 0.75))
    ax.set_title(name)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm), thumb at -60")
plt.tight_layout()
plt.savefig("models/palm_shapes.png", dpi=150)
print("saved models/palm_shapes.png")
```

### Run

```bash
.venv/bin/python -m scripts.plot_palms
```

### Check
Open `models/palm_shapes.png`. You should see flat, gentle bowl, deep bowl, small bump and wave.


---

## Step 4: Palm physics, checked by hand calculation

### Equations

**Tilting.** Instead of tilting the palm, we tilt gravity by $\alpha$ towards direction $\beta$:

$$\mathbf{g} = 9.81\,(\sin\alpha\cos\beta,\ \sin\alpha\sin\beta,\ -\cos\alpha)$$

**When a cube slips on a flat palm** (friction $\mu = 0.5$):

$$mg\sin\alpha = \mu\,mg\cos\alpha \;\Rightarrow\; \alpha = \arctan\mu = 26.6^\circ$$

**Why the simulation reads a little more.** I call it "slipped" after 10 mm, and the tilt keeps growing at $\omega = 3^\circ$/s while the cube slides:

$$x = \tfrac{1}{6}\,g\sqrt{1+\mu^2}\;\omega\,t^3 = 10\text{ mm} \;\Rightarrow\; t = 0.47\text{ s} \;\Rightarrow\; \alpha \approx 26.6^\circ + 1.4^\circ = 28.0^\circ$$

**Torque to turn a cube on a flat palm.** It depends on how the pressure is spread under a cube with side $a = 40$ mm:

$$T_\text{even} = 0.3826\,\mu m g\,a = 3.8 \text{ mN m}, \qquad T_\text{corners} = \mu m g\,\frac{a}{\sqrt2} = 6.9 \text{ mN m}$$

The simulation should land between these two.

### Type `scripts/test_palm_physics.py`

```python
"""Palm alone, no fingers: when does an object slip, and how hard is it to turn?"""
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from handgen.palm_surface import SLOTS, add_palm, palm_shapes

FRICTION, MASS, HALF = 0.5, 0.05, 0.02        # mu, kg, half size of cube / ball radius (m)


def make_scene(heights, shape):
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep="0.002", cone="elliptic", impratio="10",
                  integrator="implicitfast")
    ET.SubElement(ET.SubElement(root, "default"), "geom", friction=f"{FRICTION} 0.0001 0.0001",
                  condim="6", solref="0.005 1")
    asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1")
    add_palm(world, asset, SLOTS, heights)
    body = ET.SubElement(world, "body", name="object", pos="0 0 0.027")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", type=shape, size=f"{HALF} {HALF} {HALF}",
                  mass=f"{MASS}", rgba="0.9 0.4 0.15 1")
    return ET.tostring(root, encoding="unicode")


def settled(heights, shape):
    model = mujoco.MjModel.from_xml_string(make_scene(heights, shape))
    data = mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model, data)
    return model, data


def slip_angle(heights, shape):
    """Tilt gravity slowly in 4 directions. Return the mean angle where it has moved 10 mm."""
    angles = []
    for side in np.radians([0, 90, 180, 270]):
        model, data = settled(heights, shape)
        start, tilt = data.qpos[:2].copy(), 0.0
        while tilt < np.radians(60) and np.linalg.norm(data.qpos[:2] - start) < 0.010:
            tilt += np.radians(3) * model.opt.timestep           # 3 degrees per second
            model.opt.gravity[:] = 9.81 * np.array([np.sin(tilt) * np.cos(side),
                                                    np.sin(tilt) * np.sin(side), -np.cos(tilt)])
            mujoco.mj_step(model, data)
        angles.append(np.degrees(tilt))
    return np.mean(angles)


def turning_torque(heights):
    """Twist the cube harder and harder. Return the torque (mN m) that turns it 10 degrees."""
    model, data = settled(heights, "box")
    turned = torque = 0.0
    while turned < np.radians(10) and torque < 0.03:
        torque += 0.0033 * model.opt.timestep
        data.qfrc_applied[5] = torque
        mujoco.mj_step(model, data)
        turned += data.qvel[5] * model.opt.timestep
    return torque * 1000


if __name__ == "__main__":
    weight = FRICTION * MASS * 9.81
    print(f"THEORY, flat palm: cube slips at atan(mu) = {np.degrees(np.arctan(FRICTION)):.1f} deg")
    print(f"THEORY, flat palm: turning torque between {weight * 0.3826 * 2 * HALF * 1000:.1f} "
          f"(even pressure) and {weight * np.sqrt(2) * HALF * 1000:.1f} mN m (corners only)")
    for name, heights in palm_shapes(270).items():
        print(f"{name:7s} ball leaves at {slip_angle(heights, 'sphere'):4.1f} deg | "
              f"cube slips at {slip_angle(heights, 'box'):4.1f} deg | "
              f"turning torque {turning_torque(heights):4.1f} mN m", flush=True)
    if len(sys.argv) > 1:                                  # save one palm to open in the viewer
        with open("models/palm_test.xml", "w") as f:
            f.write(make_scene(palm_shapes(270)[sys.argv[1]], "box"))
        print("saved models/palm_test.xml")
```

### Run

```bash
.venv/bin/python -m scripts.test_palm_physics wave
```

### Check

```
THEORY, flat palm: cube slips at atan(mu) = 26.6 deg
THEORY, flat palm: turning torque between 3.8 (even pressure) and 6.9 mN m (corners only)
flat    ball leaves at  1.8 deg | cube slips at 27.9 deg | turning torque  5.9 mN m
gentle  ball leaves at  7.2 deg | cube slips at 39.2 deg | turning torque  8.3 mN m
deep    ball leaves at 38.6 deg | cube slips at 45.9 deg | turning torque 16.0 mN m
bump    ball leaves at  1.2 deg | cube slips at 24.5 deg | turning torque  0.8 mN m
wave    ball leaves at  0.1 deg | cube slips at 30.5 deg | turning torque  5.1 mN m
saved models/palm_test.xml
```

- Flat cube: **27.9 deg** in simulation, 28.0 deg by hand.
- Flat torque: **5.9 mN m**, between 3.8 and 6.9.
- The bump needs only 0.8 mN m, because the cube rests near its centre, where friction has almost no lever arm.
- The ball rolls off the wave at once, because the centre of the wave is a slope.

### Look at it

```bash
.venv/bin/python scripts/view_model.py models/palm_test.xml
```

Drag the view with the mouse. Press `Space` to pause. To push the cube, double-click it, then hold `Ctrl` and drag with the right mouse button.


### Commit

```bash
git add scripts/plot_palms.py scripts/test_palm_physics.py
```

```bash
git commit -m "Session 13: palm physics test, checked against hand calculation"
```

**Good place to stop for the night.**

---

## Step 5: Put four fingers on the palm

### Equations

**Placing a CAD finger.** Every finger has the same CAD file. Rotate it by $\psi$ so it points outwards, then move its mount point $\mathbf{c}$ to the slot:

$$\mathbf{p} = \mathbf{b}_s - R(\psi)\,\mathbf{c}$$

**Joint positions.** Each segment hangs on the one before it:

$$\text{body position} = \mathbf{j}_\text{this} - \mathbf{j}_\text{parent}, \qquad \text{mesh offset} = -\,\mathbf{j}_\text{this}$$

**Motors.** Position servos with a torque limit of 0.35 N m (from the Dextra paper):

$$\tau = \operatorname{clip}\big(k_p(q_\text{target} - q) - k_v\,\dot q,\ \pm 0.35\big), \qquad k_p = 0.5,\ k_v = 0.01$$

**What MuJoCo solves at every 2 ms step:**

$$M(q)\,\dot v + c(q,v) = \tau + J^{T} f, \qquad \lVert f_\text{sliding}\rVert \le \mu f_\text{normal}$$

### Type `handgen/palm_hand.py`

```python
"""Four CAD-mesh fingers on a shaped palm, with a cube to turn."""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from handgen.palm_surface import RADIUS, SLOTS, add_palm, direction

MESHES = Path("third_party/house_of_dextra/robot_meshes").resolve()
MOUNT_CAD = np.array([0.019395, 0.03924])     # the finger's mount point in its CAD file (m)
TIP_CAD = np.array([0.01838, 0.06902])        # a point further along the finger (m)
CURL = (-0.99942, -0.03408, 0)                # axis of the three curling joints
TORQUE = 0.35                                 # motor limit (N m), Dextra paper, Table 4
SURFACE = 0.1254                              # height of the palm edge above the floor (m)
CUBE, CUBE_MASS = 0.02, 0.05                  # half size (m), mass (kg)

# name, collision meshes, joint position in the CAD file, axis, range (degrees)
SEGMENTS = [
    ("base", ["finger_base_servo_part0"], (0.01863, 0.06172, -0.02800), (0, 0, 1), (-40, 40)),
    ("link1", ["finger_base_lever_part0", "finger_base_lever_part1", "finger_base_lever_part2",
               "finger_grammar1_part0", "finger_middle_servo_part0"],
     (0.03572, 0.06215, -0.03264), CURL, (0, 90)),
    ("link2", ["finger_middle_lever_part0", "finger_middle_lever_part1",
               "finger_middle_lever_part2", "finger_grammar2_part0", "finger_end_servo_part0"],
     (0.03457, 0.09362, -0.03378), CURL, (0, 90)),
    ("link3", ["finger_end_lever_part0", "finger_end_lever_part1", "finger_end_lever_part2",
               "finger_end_lever_part3", "finger_tip_part0", "finger_tip_part1"],
     (0.03353, 0.12510, -0.03478), CURL, (0, 90)),
]


def text(values):
    return " ".join(f"{v:.5f}" for v in values)


def add_finger(hand, contact, motors, n, slot):
    """Turn the CAD finger to its slot, then hang the four segments on each other."""
    out = direction(slot * 10)
    along = TIP_CAD - MOUNT_CAD
    turn = np.arctan2(out[1], out[0]) - np.arctan2(along[1], along[0])
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    x, y = RADIUS * out - R @ MOUNT_CAD                    # p = r - R c
    parent = ET.SubElement(hand, "body", name=f"f{n}_mount", pos=text([x, y, 0.0015]),
                           euler=f"0 0 {np.degrees(turn):.4f}")
    ET.SubElement(parent, "geom", type="mesh", mesh="finger_palm_servo_part0", group="1")

    names, parent_cad = [f"f{n}_mount"], np.zeros(3)
    for name, meshes, joint_cad, axis, limits in SEGMENTS:
        joint_cad, name = np.array(joint_cad), f"f{n}_{name}"
        body = ET.SubElement(parent, "body", name=name, pos=text(joint_cad - parent_cad))
        ET.SubElement(body, "joint", name=name, axis=text(axis), range=text(limits),
                      damping="0.01", armature="0.0015")
        for mesh in meshes:
            ET.SubElement(body, "geom", type="mesh", mesh=mesh, pos=text(-joint_cad), group="1")
        ET.SubElement(motors, "position", name=name, joint=name, kp="0.5", kv="0.01",
                      inheritrange="1", forcerange=f"{-TORQUE} {TORQUE}")
        names.append(name)
        parent, parent_cad = body, joint_cad
    ET.SubElement(parent, "site", name=f"tip{n}", pos="0 0.025 0")

    for i, a in enumerate(names):                          # parts of one finger never collide
        for b in names[i + 1:]:
            ET.SubElement(contact, "exclude", body1=a, body2=b)
    for a in names[:3]:                                    # only the outer links touch the palm
        ET.SubElement(contact, "exclude", body1="palm", body2=a)


def make_hand(heights, friction=0.8):
    """Return the MuJoCo model of the hand, palm up, with the cube above it."""
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="degree", inertiagrouprange="1 1", meshdir=str(MESHES))
    ET.SubElement(root, "option", timestep="0.002", cone="elliptic", integrator="implicitfast")
    ET.SubElement(ET.SubElement(root, "default"), "geom", solref="0.005 1", friction=f"{friction}")
    asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1")
    ET.SubElement(asset, "texture", type="skybox", builtin="flat", width="64",
                  height="64", rgb1="0.93 0.94 0.96", rgb2="0.93 0.94 0.96")   # light background
    contact, motors = ET.SubElement(root, "contact"), ET.SubElement(root, "actuator")
    sensor = ET.SubElement(root, "sensor")

    meshes = {"finger_palm_servo_part0"} | {m for s in SEGMENTS for m in s[1]}
    for mesh in sorted(meshes):
        ET.SubElement(asset, "mesh", name=mesh, file=f"{mesh}.obj")

    # The CAD hand hangs palm-down, so we turn it over. That mirrors y: slot -> -slot.
    holder = ET.SubElement(world, "body", pos=f"0 0 {SURFACE}")
    add_palm(holder, asset, [-s % 36 for s in SLOTS], heights)
    hand = ET.SubElement(world, "body", name="hand", pos="0 0 0.1", euler="180 0 0")
    for n, slot in enumerate(SLOTS):
        add_finger(hand, contact, motors, n, slot)

    cube = ET.SubElement(world, "body", name="cube", pos=f"0 0 {SURFACE + CUBE + 0.006}")
    ET.SubElement(cube, "freejoint", name="cube")
    ET.SubElement(cube, "geom", type="box", size=f"{CUBE} {CUBE} {CUBE}", mass=f"{CUBE_MASS}",
                  rgba="0.9 0.4 0.15 1", group="1")
    for kind in ("framepos", "frameangvel", "framezaxis"):           # readings 0-2, 3-5, 6-8
        ET.SubElement(sensor, kind, objtype="body", objname="cube")
    for n in range(4):                                               # readings 9-20
        ET.SubElement(sensor, "framepos", objtype="site", objname=f"tip{n}")
    ET.indent(root)
    with open("models/palm_hand.xml", "w") as f:
        f.write(ET.tostring(root, encoding="unicode"))
    return mujoco.MjModel.from_xml_path("models/palm_hand.xml")
```

### Run

```bash
.venv/bin/python -c "from handgen.palm_hand import *; from handgen.palm_surface import palm_shapes; m = make_hand(palm_shapes(90)['wave']); print(m.nbody, 'bodies', m.nu, 'motors', m.njnt, 'joints', round(m.body_mass.sum() * 1000), 'g')"
```

### Check

```
25 bodies 16 motors 17 joints 810 g
```

16 motors = 4 fingers x 4 joints. The 17th joint is the cube's free joint.

### Look at it

```bash
.venv/bin/python scripts/view_model.py models/palm_hand.xml
```

Move the sliders in the **Control** panel to curl a finger.

---

## Step 6: Two ways to move the fingers

### Equations

**A. Fixed movement.** The same motion on every palm. Finger $i$, frequency $f$, swing $S$:

$$\varphi_i = 2\pi f t + \delta_i, \qquad q_\text{side} = \pm S\sin\varphi_i$$

$$q_\text{curl} = q_\text{open} + (q_\text{close} - q_\text{open})\left(\tfrac12 + \tfrac12\tanh(3\cos\varphi_i)\right)$$

The fingers are closed while they swing forward and open while they swing back.

**B. Planner (MPC).** Your `mpc.py` tries 24 plans every 0.05 s, looks 0.25 s ahead and keeps the best:

$$J = \underbrace{\int \omega_z\,dt}_{\text{turning}} - 3\,\bar d - 5\,\bar r - 10\,[\text{dropped}] - 0.17\,\bar\gamma$$

Here $\bar d$ is the mean distance from the centre, $\bar r$ the mean distance from fingertips to cube, and $\bar\gamma$ the mean tilt.

**Score of one run.** Turning counts only while the cube is tilted less than $20^\circ$:

$$\text{score} = \begin{cases}\left|\int_0^{3\text{s}} \omega_z\,[\gamma < 20^\circ]\,dt\right| & \text{cube kept}\\[4pt] 0 & \text{cube lost}\end{cases}$$

### Type `handgen/palm_spin.py`

```python
"""Turn the cube for 3 seconds, with a fixed movement or with the MPC planner."""
import mujoco
import numpy as np

from handgen.mpc import PredictiveSampler
from handgen.palm_hand import CUBE, SURFACE

READY = np.radians([0, 50, 50, 40] * 4)       # fingers just outside the cube
LEVEL = np.cos(np.radians(20))                # turning counts only while the cube is this level


def start(model, seed):
    """Same seed = same cube angle and position, on every palm."""
    rng = np.random.default_rng(1000 + seed)
    data = mujoco.MjData(model)
    cube = data.joint("cube").qpos
    cube[:2] = rng.uniform(-0.005, 0.005, 2)
    yaw = rng.uniform(-np.pi, np.pi)
    cube[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[:16] = data.ctrl[:] = READY
    for _ in range(200):
        mujoco.mj_step(model, data)
    data.time = 0
    return data


def kept(s):
    """Is the cube still on the palm and not tipped over? Works for one or many readings."""
    x, y, z, up = s[..., 0], s[..., 1], s[..., 2], s[..., 8]
    return ((np.hypot(x, y) < 0.045) & (z > SURFACE - 0.005)
            & (z < SURFACE + CUBE + 0.03) & (up > np.cos(np.radians(45))))


class Gait:
    """Fixed movement: close, push the cube round, open, swing back."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.freq, self.swing = rng.uniform(0.7, 2.5), rng.uniform(12, 38)
        self.close = rng.uniform([72, 55, 30], [90, 85, 70])
        self.open = self.close - rng.uniform(12, 35, 3)
        self.lag = rng.choice([0, 0.25, 0.5]) * np.arange(4) * 2 * np.pi
        self.way = rng.choice([-1, 1])

    def __call__(self, data):
        phase = 2 * np.pi * self.freq * data.time + self.lag
        grip = 0.5 + 0.5 * np.tanh(3 * np.cos(phase))
        side = self.way * self.swing * np.sin(phase)
        curl = self.open + (self.close - self.open) * grip[:, None]
        return np.radians(np.column_stack([side, curl]).ravel())


def objective(model, s):
    """Score of each imagined future: turning, minus drifting, dropping and tipping."""
    on = np.cumprod(kept(s), axis=1)
    turned = (s[..., 5] * on * (s[..., 8] > LEVEL)).sum(1) * model.opt.timestep
    drift = np.hypot(s[..., 0], s[..., 1]).mean(1)
    tips = s[..., 9:21].reshape(*s.shape[:2], 4, 3)
    reach = np.linalg.norm(tips - s[..., None, 0:3], axis=-1).mean((1, 2))
    tilt = np.arccos(np.clip(s[..., 8], -1, 1)).mean(1)
    return turned - 3 * drift - 5 * reach - 10 * (1 - on[:, -1]) - 0.17 * tilt


def planner(model, seed):
    mpc = PredictiveSampler(model, num_samples=24, seed=seed, objective=objective)
    mpc.thread_data = mpc.thread_data[:1]         # one thread: we already run 4 tests at once
    mpc.plan = np.tile(READY, (5, 1))
    return mpc


def episode(model, controller, seed, seconds=3.0):
    """Return (degrees turned, was the cube kept?)."""
    data, turned = start(model, seed), 0.0
    while data.time < seconds:
        data.ctrl[:] = controller(data)
        mujoco.mj_step(model, data)
        s = data.sensordata
        if not kept(s):
            return np.degrees(turned), False
        turned += s[5] * (s[8] > LEVEL) * model.opt.timestep
    return np.degrees(turned), True
```

---

## Step 7: The fair comparison

### Why it's fair
- Only the 7 heights change. The fingers, cube, friction and motors are the same.
- Every palm gets the same starts and the same movements.
- The flat palm is built from the same columns as the others.

### Equations

Compare each palm with flat, **run by run**, then average:

$$\Delta_i = \text{score}_i^{\text{palm}} - \text{score}_i^{\text{flat}}, \qquad \bar\Delta = \frac1N\sum_i \Delta_i$$

The 95% range is a bootstrap: redraw the $N$ runs 4000 times and take the middle 95% of the averages. **If the range includes 0, we can't say that palm is different from flat.**

### Type `scripts/compare_palms.py`

```python
"""Five palms, same fingers, same starts. Usage: python -m scripts.compare_palms gait 100"""
import json
import sys
from multiprocessing import get_context

import mujoco
import numpy as np

from handgen.palm_hand import CUBE, SURFACE, make_hand
from handgen.palm_spin import Gait, episode, planner
from handgen.palm_surface import palm_shapes

PALMS = palm_shapes(thumb_deg=90)             # the hand is turned over, so the thumb is at +y


def reaches(model, gait):
    """Closed fingers touch a centred cube with 2 or more fingers, open fingers with none."""
    touching = []
    for curl in (gait.close, gait.open):
        data = mujoco.MjData(model)
        data.joint("cube").qpos[:3] = [0, 0, SURFACE + CUBE]
        data.qpos[:16] = np.radians([0, *curl] * 4)
        mujoco.mj_forward(model, data)
        pairs = [{model.body(model.geom_bodyid[g]).name for g in c.geom} for c in data.contact]
        touching.append(len({b[:2] for p in pairs if "cube" in p for b in p - {"cube", "palm"}}))
    return touching[0] >= 2 and touching[1] == 0


def run(job):
    kind, palm, seed = job
    controller = Gait(seed) if kind == "gait" else planner(MODELS[palm], seed)
    turned, kept = episode(MODELS[palm], controller, seed)
    return palm, seed, float(turned), bool(kept)


def report(results, seeds):
    """Score = degrees turned, or 0 if the cube was lost. Compared with flat, seed by seed."""
    table = {(p, s): (abs(t) * k, k) for p, s, t, k in results}
    pick = np.random.default_rng(0).integers(0, len(seeds), (4000, len(seeds)))
    score = {p: np.array([table[p, s][0] for s in seeds]) for p in PALMS}
    for p in PALMS:
        saved = np.mean([table[p, s][1] for s in seeds]) * 100
        gain = score[p] - score["flat"]
        low, high = np.percentile(gain[pick].mean(1), [2.5, 97.5])
        print(f"{p:7s} kept {saved:5.1f}% | score {score[p].mean():6.1f} deg | "
              f"against flat {gain.mean():+7.1f}  (95% range {low:+.1f} to {high:+.1f})")


if __name__ == "__main__":
    kind, count = sys.argv[1], int(sys.argv[2])
    MODELS = {name: make_hand(heights) for name, heights in PALMS.items()}
    seeds, seed = [], 1000 if kind == "gait" else 100
    while len(seeds) < count:
        if kind == "mpc" or reaches(MODELS["flat"], Gait(seed)):
            seeds.append(seed)
        seed += 1
    jobs = [(kind, palm, s) for s in seeds for palm in PALMS]
    with get_context("fork").Pool(4) as pool:
        results = pool.map(run, jobs, chunksize=1)
    with open(f"models/palms_{kind}.json", "w") as f:
        json.dump(results, f)
    print(f"{kind}: {count} runs on each palm")
    report(results, seeds)
```

### Run

```bash
.venv/bin/python -m scripts.compare_palms gait 100
```

```bash
.venv/bin/python -m scripts.compare_palms mpc 10
```

### Check

```
gait: 100 runs on each palm
flat    kept  69.0% | score   55.0 deg | against flat    +0.0  (95% range +0.0 to +0.0)
gentle  kept  55.0% | score   43.1 deg | against flat   -11.9  (95% range -28.2 to +2.7)
deep    kept  11.0% | score    6.2 deg | against flat   -48.7  (95% range -64.0 to -36.0)
bump    kept  71.0% | score   79.5 deg | against flat   +24.5  (95% range +9.3 to +40.0)
wave    kept  67.0% | score   44.4 deg | against flat   -10.6  (95% range -27.9 to +5.9)
```

```
mpc: 10 runs on each palm
flat    kept 100.0% | score  426.4 deg | against flat    +0.0  (95% range +0.0 to +0.0)
gentle  kept 100.0% | score  451.4 deg | against flat   +25.0  (95% range -131.3 to +178.5)
deep    kept  50.0% | score  287.0 deg | against flat  -139.4  (95% range -385.2 to +110.8)
bump    kept 100.0% | score  608.0 deg | against flat  +181.6  (95% range +31.3 to +333.1)
wave    kept  90.0% | score  469.2 deg | against flat   +42.8  (95% range -136.6 to +214.6)
```

Your numbers can differ a little on another computer, because contact simulation is very sensitive. The order should be similar. If you have time, run `gait 400`, which gives narrower ranges.

### Commit

```bash
git add handgen/palm_hand.py handgen/palm_spin.py scripts/compare_palms.py
```

```bash
git commit -m "Session 13: four-finger hand on shaped palms, fair comparison"
```

---

## Step 8: Film it

### Type `scripts/film_palm.py`

```python
"""Save a video of one palm. Usage: MUJOCO_GL=egl python -m scripts.film_palm wave 100"""
import sys

import imageio.v2 as imageio
import mujoco

from handgen.palm_hand import make_hand
from handgen.palm_spin import planner, start
from handgen.palm_surface import palm_shapes

name, seed = sys.argv[1], int(sys.argv[2])
model = make_hand(palm_shapes(thumb_deg=90)[name])
model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
model.vis.headlight.ambient[:] = 0.3
for g in range(model.ngeom):                              # dark fingers, so the palm stands out
    if model.body(model.geom_bodyid[g]).name.startswith("f"):
        model.geom_rgba[g] = [0.3, 0.33, 0.4, 1]

data, controller = start(model, seed), planner(model, seed)
camera, show = mujoco.MjvCamera(), mujoco.MjvOption()
camera.lookat[:] = [0, 0, 0.14]
camera.distance, camera.azimuth, camera.elevation = 0.42, 150, -50
show.sitegroup[:] = 0
renderer = mujoco.Renderer(model, 720, 1280)
with imageio.get_writer(f"models/palm_{name}.mp4", fps=30) as video:
    for frame in range(90):                               # 3 seconds
        while data.time < frame / 30:
            data.ctrl[:] = controller(data)
            mujoco.mj_step(model, data)
        renderer.update_scene(data, camera, show)
        video.append_data(renderer.render())
print(f"saved models/palm_{name}.mp4")
```

### Run

```bash
MUJOCO_GL=egl .venv/bin/python -m scripts.film_palm flat 119
```

```bash
MUJOCO_GL=egl .venv/bin/python -m scripts.film_palm bump 119
```

```bash
MUJOCO_GL=egl .venv/bin/python -m scripts.film_palm wave 119
```

Start number 119 was picked because every palm turns the cube close to its usual amount in that run. It isn't the best run.

### Commit

```bash
git add scripts/film_palm.py
```

```bash
git commit -m "Session 13: film the palms"
```

```bash
git push -u origin palm-surface
```

---

# Results so far (the big runs, done beforehand)

Score = degrees the cube turned in 3 seconds, or 0 if it was lost.

| Palm | Fixed movement, 414 runs | Planner, 40 runs |
|---|---|---|
| Flat | 52 | 438 |
| Gentle bowl, 6 mm | 48 (no clear difference) | 514 (**+77**, range +19 to +130) |
| Deep bowl, 12 mm | 7 (**-45**, range -52 to -38) | 304 (**-134**, range -235 to -33) |
| **Small bump, 2 mm** | **81 (+29, range +21 to +37)** | **545 (+107, range +39 to +183)** |
| **Wave, 4 mm** | 38 (**-14**, range -22 to -7) | 519 (**+82**, range +9 to +151) |

**What it says**
1. **The small bump was the only palm that beat flat in both tests.** With less friction (0.5 instead of 0.8, fixed movement) it won again, and there the gentle bowl beat flat too, by less.
2. **The wave depends on the controller.** With a fixed movement it is worse than flat. With a planner that can adapt, it is better.
3. **The deep bowl loses the cube.** It is best at holding a ball (step 4), but a 40 mm cube tips into the pit.

**What it does not say**
- One cube size, one finger layout, simulation only. Nothing has been built yet.
- The bump and deep bowl heights came from an earlier test with no fingers. The wave height (4 mm) was simply chosen. Other heights may do better.
- A 2 mm bump is small. Print accuracy and soft fingertips could change the result.

---

**How it was made:** Shahriar chose the question and the wave shape. Claude (Anthropic's AI assistant) wrote the code and this guide.
