"""Score a hand design on a task: SPIN the cube on the palm (around the vertical axis).

The four pieces of an evaluation:
  task       - what the hand should do (spin the cube, keep it on the palm)
  controller - how the motors move (WaveController here, PredictiveSampler in mpc.py)
  episode    - how long we test (EPISODE_SECONDS, or until the cube leaves the palm)
  score      - one number for "how well" (turns of the cube; 0 if it leaves the palm)

A controller is any object made as Controller(model, fingers, **settings)
that, when called with the current MjData, returns the motor targets.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from handgen.hand import PALM_HALF, PALM_HEIGHT, make_hand_xml

EPISODE_SECONDS = 3.0
PALM_TOP = PALM_HEIGHT + PALM_HALF[2]  # cube center below this = fell off
LIFT_LIMIT = 0.03                      # cube center this far above the palm = thrown
MAX_TILT_DEG = 20                      # spin only counts while the cube is this flat


def on_palm(pos):
    """True where the cube is still on the palm. Works for one position (x, y, z)
    or for a whole array of them (..., 3) - numpy handles both the same way."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    inside = np.maximum(np.abs(x), np.abs(y)) < PALM_HALF[0]
    return inside & (z > PALM_TOP) & (z < PALM_TOP + LIFT_LIMIT)


def tilt_deg(up):
    """How far the cube is tipped from lying flat, in degrees.

    up: the vertical (z) parts of the cube's x, y, z axes, shape (..., 3).
    A flat cube has one axis pointing straight up (|z part| = 1) -> tilt 0.
    """
    most_vertical = np.clip(np.abs(up).max(axis=-1), 0, 1)
    return np.degrees(np.arccos(most_vertical))


def cube_up_parts(sensordata, model):
    """Pick the z parts of the cube's three axis sensors out of a sensor reading array."""
    idx = [model.sensor(f"cube_{a}axis").adr[0] + 2 for a in "xyz"]
    return sensordata[..., idx]


class WaveController:
    """Every finger opens and closes in a rhythm. Each finger's timing is shifted by
    its angle around the palm, so the pushes travel around the cube like a stadium wave.

    center, amp: middle angle and swing size of each joint (degrees)
    freq:        how many open-close cycles per second
    """

    def __init__(self, model, fingers, center=40, amp=30, freq=2):
        self.center, self.amp, self.freq = center, amp, freq

        # For every motor, find its finger and that finger's angle around the palm.
        # Motor names look like "f2_motor1" -> finger number 2.
        phases = []
        for a in range(model.nu):
            finger_number = int(model.actuator(a).name.split("_")[0][1:])
            f = fingers[finger_number]
            phases.append(math.atan2(f.y, f.x))  # angle of the finger's mount spot
        self.phase = np.array(phases)

        self.low, self.high = model.actuator_ctrlrange.T  # allowed targets per motor

    def __call__(self, data):
        """Target angle for every motor right now (one numpy array, all motors at once)."""
        t = data.time
        target_deg = self.center + self.amp * np.sin(2 * np.pi * self.freq * t - self.phase)
        return np.clip(np.radians(target_deg), self.low, self.high)


@dataclass
class SpinResult:
    turns: float    # signed turns around vertical (+ = counterclockwise seen from above)
    dropped: bool   # did the cube leave the palm?

    @property
    def score(self):
        """Higher is better. Either direction counts; losing the cube scores 0."""
        return 0.0 if self.dropped else abs(self.turns)


class SpinTask:
    """One hand + cube + controller, simulated one step at a time."""

    def __init__(self, fingers, controller_class=WaveController, **controller_settings):
        self.model = mujoco.MjModel.from_xml_string(make_hand_xml(fingers))
        self.data = mujoco.MjData(self.model)
        self.fingers = fingers
        self.controller_class = controller_class
        self.controller_settings = controller_settings
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.controller = self.controller_class(self.model, self.fingers,
                                                **self.controller_settings)
        self.turned = 0.0
        self.dropped = False

    def step(self):
        self.data.ctrl[:] = self.controller(self.data)
        mujoco.mj_step(self.model, self.data)

        # The sensors give the cube's position and spin speed in world coordinates.
        # (Session 5 computed the spin by hand with a rotation matrix - same result.)
        if not on_palm(self.data.sensor("cube_pos").data):
            self.dropped = True
            return

        # Spin only counts while the cube lies (nearly) flat - no credit for
        # spinning while balanced on an edge. Tipping is not a drop; it can recover.
        if tilt_deg(cube_up_parts(self.data.sensordata, self.model)) < MAX_TILT_DEG:
            spin_speed = self.data.sensor("cube_angvel").data[2]  # around vertical (z)
            self.turned += spin_speed * self.model.opt.timestep   # radians

    def result(self):
        return SpinResult(turns=self.turned / (2 * math.pi), dropped=self.dropped)


def evaluate_spin(fingers, controller_class=WaveController, **controller_settings):
    """Run one full episode as fast as possible (stop early if the cube leaves the palm)."""
    task = SpinTask(fingers, controller_class, **controller_settings)
    while task.data.time < EPISODE_SECONDS and not task.dropped:
        task.step()
    return task.result()
