"""Save pictures and short videos of the simulation (for the portfolio website).

Run from the project folder (~1 min):
    MUJOCO_GL=egl .venv/bin/python -m scripts.render_snapshots

MUJOCO_GL=egl draws on the graphics card without opening a window.
Everything is saved to media/: JPG pictures and MP4 videos (with a poster picture each).
Needs: pip install pillow imageio imageio-ffmpeg
"""

import os
import random

import imageio.v2 as imageio
import mujoco
from PIL import Image

from handgen.evaluate import SpinTask
from handgen.grammar import random_design, to_finger_specs
from handgen.hand import make_hand_xml
from handgen.mpc import PredictiveSampler
from handgen.screw import ScrewTask
from scripts.watch_spin import load_design

OUT = "media"
WIDTH, HEIGHT = 960, 720
FPS = 30

# A soft grey sky instead of black. It is only for looks: it changes nothing in the physics.
SKY = ('<asset><texture type="skybox" builtin="gradient" rgb1="0.92 0.93 0.95" '
       'rgb2="0.55 0.58 0.62" width="512" height="512"/></asset>')


def with_sky(task, obj):
    """Rebuild the task's model with a sky added, then start the episode again."""
    xml = make_hand_xml(task.fingers, obj=obj)
    xml = xml.replace("<worldbody>", SKY + "<worldbody>", 1)
    task.model = mujoco.MjModel.from_xml_string(xml)
    task.model.vis.global_.offwidth, task.model.vis.global_.offheight = WIDTH, HEIGHT
    task.data = mujoco.MjData(task.model)
    task.reset()
    return task


class Camera:
    """Renders pictures of a task from one viewpoint."""

    def __init__(self, task, azimuth=135, elevation=-30, distance=0.3):
        self.task = task
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0, 0, 0.085)
        self.camera.azimuth, self.camera.elevation = azimuth, elevation
        self.camera.distance = distance
        self.renderer = mujoco.Renderer(task.model, HEIGHT, WIDTH)

    def picture(self):
        self.renderer.update_scene(self.task.data, self.camera)
        return self.renderer.render()  # (height, width, 3) array of 0-255 values


def save_jpg(path, pixels):
    Image.fromarray(pixels).save(path, quality=88)
    print(f"  saved {path}")


def record(task, path, seconds=3.0, **view):
    """Play one episode and save it as an MP4, plus a poster picture from the middle."""
    cam = Camera(task, **view)
    steps_per_frame = round(1 / (FPS * task.model.opt.timestep))
    frames = []
    while task.data.time < seconds:
        if len(frames) * steps_per_frame <= round(task.data.time / task.model.opt.timestep):
            frames.append(cam.picture())
        task.step()
    imageio.mimwrite(path, frames, fps=FPS, quality=8, macro_block_size=8)
    print(f"  saved {path} ({len(frames)} frames)")
    save_jpg(path.replace(".mp4", "-poster.jpg"), frames[len(frames) // 2])
    return task.result()


def main():
    os.makedirs(OUT, exist_ok=True)
    champion = load_design("results/best_evolved.json")

    # 1. Video: the evolved champion spinning the cube (MPC controller).
    task = with_sky(SpinTask(champion, PredictiveSampler), obj="cube")
    result = record(task, f"{OUT}/spin-champion.mp4")
    print(f"     spin score in this video: {result.score:.2f} turns")

    # 2. Pictures: hands straight out of the grammar, at rest (shows the variety).
    rng = random.Random(0)
    for n in range(4):
        fingers = to_finger_specs(random_design(rng)[0])
        task = with_sky(SpinTask(fingers, PredictiveSampler), obj="cube")
        while task.data.time < 0.3:
            task.step()
        save_jpg(f"{OUT}/grammar-design-{n}.jpg", Camera(task, azimuth=120 + 40 * n).picture())

    # 3. Video: the screw task with the best screwer so far (random_2 from screw_vs_spin).
    rng = random.Random(0)
    designs = [to_finger_specs(random_design(rng)[0]) for _ in range(3)]
    task = with_sky(ScrewTask(designs[2]), obj="nut")
    result = record(task, f"{OUT}/screw-best.mp4", elevation=-25)
    print(f"     turns tightened in this video: {result.turns:.3f}")


if __name__ == "__main__":
    main()
