"""Predictive sampling: a controller that plans by imagining possible futures (MPC).

MPC = Model Predictive Control. Because we HAVE a model of the world (the MuJoCo
simulation), the controller can try things out "in its head" before acting:

  every 0.05 s:
    1. take the current plan (motor targets for the next 0.25 s)
    2. make many noisy copies of it
    3. simulate every copy from the CURRENT state, 0.25 s into the future
    4. score each imagined future (did the cube spin? did it stay on the palm?)
    5. keep the best copy, do only its first 0.05 s, then repeat from step 1

It needs no training and works for any hand the grammar makes, which is why
RoboGrammar evaluates its designs with MPC.
"""

import os

import mujoco
import numpy as np
from mujoco import rollout

from handgen.evaluate import MAX_TILT_DEG, cube_up_parts, on_palm, tilt_deg

# How much each part of an imagined future counts:
# (Session 9: off-center and tilt penalties lowered to 0.3x. With firm contacts, spin is
#  harder to get, and the old penalties made the planner avoid touching the cube at all.)
OFF_CENTER_PENALTY = 3.0   # per meter of average distance from the palm center
DROP_PENALTY = 10.0        # losing the cube is far worse than any spin gained
TILT_PENALTY = 0.003       # per degree of average tilt: prefer keeping the cube flat


def spin_objective(model, sensors):
    """Score imagined futures for the SPIN task.

    sensors: (samples, steps, readings) -> one score per sample (higher = better).
    """
    adr = model.sensor("cube_pos").adr[0]
    pos = sensors[:, :, adr: adr + 3]
    spin = sensors[:, :, model.sensor("cube_angvel").adr[0] + 2]  # z part of the spin
    tilt = tilt_deg(cube_up_parts(sensors, model))  # (samples, steps)
    # still_on[s, t] = cube has stayed on the palm up to step t (once off, always off)
    still_on = np.cumprod(on_palm(pos), axis=1)
    counts = still_on * (tilt < MAX_TILT_DEG)  # same rule as the real task

    spin_gained = (spin * counts).sum(axis=1) * model.opt.timestep
    off_center = np.hypot(pos[:, :, 0], pos[:, :, 1]).mean(axis=1)
    dropped = 1 - still_on[:, -1]
    return (spin_gained - OFF_CENTER_PENALTY * off_center - DROP_PENALTY * dropped
            - TILT_PENALTY * tilt.mean(axis=1))


class PredictiveSampler:
    """Same interface as WaveController: make it with (model, fingers), call it with data.

    objective: function (model, sensors) -> score per imagined future.
               Defaults to spin_objective; the screw task passes its own.
    """

    def __init__(self, model, fingers=None, num_samples=24, knots=5, knot_seconds=0.05,
                 noise=0.4, seed=0, objective=spin_objective):
        self.model = model
        self.objective = objective
        self.num_samples = num_samples
        self.noise = noise  # how different the copies are from the plan (radians)
        self.rng = np.random.default_rng(seed)
        self.low, self.high = model.actuator_ctrlrange.T

        # The plan is a short list of "knots": one target per motor for each 0.05 s slice.
        self.steps_per_knot = round(knot_seconds / model.opt.timestep)
        start = np.clip(np.radians(30), self.low, self.high)  # begin half-closed
        self.plan = np.tile(start, (knots, 1))                # shape: (knots, motors)

        # Scratch space for the imagined futures, one MjData per CPU thread.
        threads = min(8, os.cpu_count() or 1)
        self.thread_data = [mujoco.MjData(model) for _ in range(threads)]
        self.state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.state = np.empty(mujoco.mj_stateSize(model, self.state_spec))

        self.steps_left = 0       # steps until the next re-plan
        self.current = self.plan[0]

    def __call__(self, data):
        if self.steps_left == 0:
            self.current = self.replan(data)
            self.steps_left = self.steps_per_knot
        self.steps_left -= 1
        return self.current

    def replan(self, data):
        # 1-2. Noisy copies of the plan. Copy 0 is the plan itself, so we never get worse.
        noise = self.rng.normal(0, self.noise, (self.num_samples, *self.plan.shape))
        candidates = np.clip(self.plan + noise, self.low, self.high)
        candidates[0] = self.plan

        # 3. Imagine all futures at once. Each knot is held for steps_per_knot steps.
        mujoco.mj_getState(self.model, data, self.state, self.state_spec)
        controls = np.repeat(candidates, self.steps_per_knot, axis=1)  # (samples, steps, motors)
        _, sensors = rollout.rollout(self.model, self.thread_data, self.state, controls,
                                     persistent_pool=True)

        # 4. Score each future with the task's objective (same rules as the real task).
        best = candidates[np.argmax(self.objective(self.model, sensors))]

        # 5. Shift the best plan forward one knot (repeat the last knot at the end).
        self.plan = np.concatenate([best[1:], best[-1:]])
        return best[0]
