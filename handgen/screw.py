"""The SCREW task: tighten a nut on a bolt (turn it clockwise, seen from above).

Same four pieces as the spin task (see evaluate.py):
  task       - tighten the nut
  controller - PredictiveSampler with screw_objective
  episode    - 3 seconds
  score      - turns tightened (negative if the hand loosened it)
The nut can't fall off (its joints keep it on the bolt), so there is no "dropped" rule.
"""

import math
from dataclasses import dataclass

import mujoco

from handgen.evaluate import EPISODE_SECONDS
from handgen.hand import make_hand_xml
from handgen.mpc import PredictiveSampler


def screw_objective(model, sensors):
    """Score imagined futures: how much did the nut turn CLOCKWISE (tighten)?

    The nut's turn angle is positive counter-clockwise, so tightening = negative speed.
    """
    speed = sensors[:, :, model.sensor("nut_angvel").adr[0]]   # (samples, steps), rad/s
    return -speed.sum(axis=1) * model.opt.timestep               # radians tightened


@dataclass
class ScrewResult:
    turns: float  # turns tightened (clockwise); negative = loosened

    @property
    def score(self):
        return self.turns


class ScrewTask:
    """One hand + bolt + nut + controller, simulated one step at a time."""

    def __init__(self, fingers, controller_class=PredictiveSampler, **controller_settings):
        self.model = mujoco.MjModel.from_xml_string(make_hand_xml(fingers, obj="nut"))
        self.data = mujoco.MjData(self.model)
        self.fingers = fingers
        self.controller_class = controller_class
        if controller_class is PredictiveSampler:
            controller_settings.setdefault("objective", screw_objective)
        self.controller_settings = controller_settings
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.controller = self.controller_class(self.model, self.fingers,
                                                **self.controller_settings)
        self.start_angle = self.data.sensor("nut_angle").data[0]

    def step(self):
        self.data.ctrl[:] = self.controller(self.data)
        mujoco.mj_step(self.model, self.data)

    def result(self):
        turned = self.data.sensor("nut_angle").data[0] - self.start_angle
        return ScrewResult(turns=-turned / (2 * math.pi))  # clockwise = tightening = positive


def evaluate_screw(fingers, controller_class=PredictiveSampler, **controller_settings):
    """Run one full 3-second screwing episode as fast as possible."""
    task = ScrewTask(fingers, controller_class, **controller_settings)
    while task.data.time < EPISODE_SECONDS:
        task.step()
    return task.result()


def average_screw_score(fingers, repeats=3, **controller_settings):
    """Average over several MPC seeds (one run is partly luck - see session 9)."""
    scores = [evaluate_screw(fingers, seed=s, **controller_settings).score for s in range(repeats)]
    return sum(scores) / len(scores)
