"""Compare two grip forces from the same Panda snapshot and render the README demo."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from robophysics.camera import Pinhole
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera


def transfer(env, initial, force):
    """Repeat the transfer from tests/test_panda.py at 25 control intervals per second."""
    yield env.restore(initial)
    for y, z, grip, count in [
        (-0.015, 0.385, -6.0, 15),
        (-0.015, 0.385, force, 9),
        (-0.015, 0.465, force, 12),
        (0.095, 0.465, force, 15),
        (0.095, 0.386, force, 12),
        (0.095, 0.386, -7.0, 10),
        (0.095, 0.460, -7.0, 13),
    ]:
        for _ in range(count):
            obs, _ = env.advance([0.32, y, z, grip])
            yield obs


def render(path):
    env = Panda()
    start = env.reset(xy=(0.32, -0.015))
    initial = env.snapshot()
    width, height = 480, 314
    lens = Pinhole(width, height, (0.82, -0.18, 0.69), (0.32, 0.035, 0.455), fovy=32)
    camera = PandaCamera(env, camera=lens, samples=3)
    camera.configure({"blue": (0.32, 0.095), "orange": (0.32, -0.015)})
    forces = (12.0, 0.5)
    trials = [list(transfer(env, initial, force)) for force in forces]
    for force, trial in zip(forces, trials, strict=True):
        peak = max(obs["object"][2] for obs in trial) - start["object"][2]
        print(
            f"{force:g} N per finger, peak lift {peak * 1000:.1f} mm, "
            f"final y {trial[-1]['object'][1] * 1000:.1f} mm"
        )

    font = ImageFont.load_default(size=21)
    frames = []
    for pair in zip(*trials, strict=True):
        frame = Image.new("RGB", (2 * width + 4, height + 50), "#111924")
        draw = ImageDraw.Draw(frame)
        for i, obs in enumerate(pair):
            x = i * (width + 4)
            rgb, _, _ = camera.capture(obs)
            frame.paste(Image.fromarray(rgb), (x, 50))
            lift = round(1000 * (obs["object"][2] - start["object"][2]))
            draw.text((x + 18, 14), f"{forces[i]:g} N per finger", "#ffffff", font)
            draw.text((x + 307, 14), f"Lift  {lift} mm", "#85dae1", font)
        frames.append(frame)
    durations = [360] + [40] * (len(frames) - 2) + [1000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output GIF path")
    render(parser.parse_args().output)
