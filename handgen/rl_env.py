"""The spin task as a Gymnasium environment, so RL libraries can train on it.

Every RL environment answers two questions:
  reset() -> "start a new episode; here is what you see"
  step(action) -> "I did that; here is what you see now, your reward, and is it over?"

We reuse SpinTask, so the rules (spin counts only while flat and on the palm,
3-second episodes, a drop ends the episode) are EXACTLY the same as for MPC.
"""

import gymnasium as gym
import mujoco
import numpy as np

from handgen.evaluate import EPISODE_SECONDS, SpinTask

CONTROL_SECONDS = 0.05  # the agent decides every 0.05 s (like one MPC knot)
DROP_PENALTY = 1.0      # extra negative reward for losing the cube


def randomize_cube_start(task, rng):
    """Shift the cube up to 3 mm and turn it to a random angle ("domain randomization").

    Used by RL training AND by the RL-vs-MPC comparison, so both face the same starts.
    """
    m, d = task.model, task.data
    q = m.jnt_qposadr[m.body("cube").jntadr[0]]
    d.qpos[q: q + 2] += rng.uniform(-0.003, 0.003, 2)               # off-center
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[q + 3: q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]  # turned around z
    mujoco.mj_forward(m, d)


class HeldAction:
    """A 'controller' that just repeats the motor targets the RL agent chose last."""

    def __init__(self, model, fingers=None):
        low, high = model.actuator_ctrlrange.T
        self.target = np.clip(np.radians(30), low, high)  # start half-closed, like MPC

    def __call__(self, data):
        return self.target


class SpinEnv(gym.Env):
    """One fixed hand design; the agent learns to spin the cube with it."""

    def __init__(self, fingers, randomize_start=True, seed=None):
        self.task = SpinTask(fingers, HeldAction)
        m = self.task.model
        self.low, self.high = m.actuator_ctrlrange.T
        self.frame_skip = round(CONTROL_SECONDS / m.opt.timestep)  # physics steps per decision
        self.randomize_start = randomize_start
        self.rng = np.random.default_rng(seed)

        # Which joint does each motor drive? (to read finger angles and speeds)
        joints = m.actuator_trnid[:, 0]
        self.joint_qpos = m.jnt_qposadr[joints]
        self.joint_dof = m.jnt_dofadr[joints]

        self.rest_pos = None  # cube position at the start of the episode, filled at reset

        # Actions: one number per motor in [-1, 1], mapped to that motor's angle range.
        # (Neural networks work best with inputs and outputs around -1..1.)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), dtype=np.float32)
        obs_size = len(self._observe(np.zeros(m.nu)))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_size,), dtype=np.float32)
        self.last_action = np.zeros(m.nu)

    def _observe(self, last_action):
        """Everything the agent sees, scaled to roughly -1..1."""
        d = self.task.data
        cube_pos = d.sensor("cube_pos").data - (self.rest_pos if self.rest_pos is not None else 0)
        return np.concatenate([
            d.qpos[self.joint_qpos],                  # finger joint angles (radians)
            0.1 * d.qvel[self.joint_dof],             # finger joint speeds
            20.0 * cube_pos,                          # cube offset from start (×20: cm-ish)
            0.1 * d.sensor("cube_angvel").data,       # cube spin speed
            d.sensor("cube_xaxis").data,              # cube orientation, as its three axes
            d.sensor("cube_yaxis").data,
            d.sensor("cube_zaxis").data,
            last_action,                              # what I did last time
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.task.reset()
        d = self.task.data

        if self.randomize_start:
            # A slightly different start each episode, so the agent can't just memorize
            # one exact situation.
            randomize_cube_start(self.task, self.rng)

        self.rest_pos = d.sensor("cube_pos").data.copy()
        self.last_action = np.zeros(self.task.model.nu)
        return self._observe(self.last_action), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.task.controller.target = self.low + (action + 1) / 2 * (self.high - self.low)
        self.last_action = action

        turned_before = self.task.turned
        for _ in range(self.frame_skip):
            self.task.step()
            if self.task.dropped:
                break

        reward = self.task.turned - turned_before   # spin gained (radians), same rules as MPC
        terminated = self.task.dropped
        if terminated:
            reward -= DROP_PENALTY
        truncated = self.task.data.time >= EPISODE_SECONDS
        info = {"score": self.task.result().score} if (terminated or truncated) else {}
        return self._observe(action), reward, terminated, truncated, info
