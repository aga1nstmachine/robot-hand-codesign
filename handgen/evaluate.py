"""Score a hand design on a task: SPIN the cube on the palm (around the vertical axis).

The four pieces of an evaluation:
  task       - what the hand should do (spin the cube)
  controller - how the motors move (WaveController, works for any hand)
  episode    - how long we test (EPISODE_SECONDS)
  score      - one number for "how well" (turns of the cube; 0 if it falls off)
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from handgen.hand import PALM_HALF, PALM_HEIGHT, make_hand_xml

EPISODE_SECONDS = 3.0
PALM_TOP = PALM_HEIGHT + PALM_HALF[2]  # if the cube's center drops below this, it fell off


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

    def __call__(self, t):
        """Target angle for every motor at time t (one numpy array, all motors at once)."""
        target_deg = self.center + self.amp * np.sin(2 * np.pi * self.freq * t - self.phase)
        return np.clip(np.radians(target_deg), self.low, self.high)


@dataclass
class SpinResult:
    turns: float    # signed turns around vertical (+ = counterclockwise seen from above)
    dropped: bool   # did the cube fall off the palm?

    @property
    def score(self):
        """Higher is better. Either direction counts; dropping the cube scores 0."""
        return 0.0 if self.dropped else abs(self.turns)


class SpinTask:
    """One hand + cube + controller, simulated one step at a time."""

    def __init__(self, fingers, **controller_settings):
        self.model = mujoco.MjModel.from_xml_string(make_hand_xml(fingers))
        self.data = mujoco.MjData(self.model)
        self.controller = WaveController(self.model, fingers, **controller_settings)

        cube = self.model.body("cube")
        self.cube_id = cube.id
        joint = cube.jntadr[0]                       # the cube's freejoint
        self.cube_qpos = self.model.jnt_qposadr[joint]  # where its position lives in qpos
        self.cube_dof = self.model.jnt_dofadr[joint]    # where its velocity lives in qvel
        self.turned = 0.0

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.turned = 0.0

    def step(self):
        self.data.ctrl[:] = self.controller(self.data.time)
        mujoco.mj_step(self.model, self.data)

        # Add up the spin: (spin speed around vertical) x (time step) = a small turn.
        # The freejoint's angular velocity is in the CUBE's own frame, so rotate it
        # into the world frame with the cube's rotation matrix, then take the z part.
        omega_local = self.data.qvel[self.cube_dof + 3: self.cube_dof + 6]
        rotation = self.data.xmat[self.cube_id].reshape(3, 3)
        omega_world = rotation @ omega_local
        self.turned += omega_world[2] * self.model.opt.timestep  # radians

    def result(self):
        x, y, z = self.data.qpos[self.cube_qpos: self.cube_qpos + 3]
        off_palm = max(abs(x), abs(y)) > PALM_HALF[0]
        dropped = bool(z < PALM_TOP or off_palm)
        return SpinResult(turns=self.turned / (2 * math.pi), dropped=dropped)


def evaluate_spin(fingers, **controller_settings):
    """Run one full episode as fast as possible and return its SpinResult."""
    task = SpinTask(fingers, **controller_settings)
    while task.data.time < EPISODE_SECONDS:
        task.step()
    return task.result()
