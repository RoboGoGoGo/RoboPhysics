"""Record matched robot starts, camera channels and a closed-loop filling controller."""

import numpy as np
from PIL import Image, ImageDraw

from robophysics.camera import Pinhole
from robophysics.fill import dispense, make_station, scale_ml
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.rigid import Body
from robophysics.world_batch import WorldBatch
from scripts.grip_demo import transfer

from .view import BLUE, GOLD, INK, RED, STEEL, TEAL, WHITE, H, W, backdrop, label


def _place(env, state, selected):
    """Use the commands from the matched-start test in tests/test_panda.py."""
    initial = env.restore(state)
    yield initial
    x = initial["body_position"][selected, 0]
    for y, z, grip, n in [
        (0, 0.385, -6, 16),
        (0, 0.385, 12, 10),
        (0, 0.465, 12, 12),
        (0.1, 0.465, 12, 17),
        (0.1, 0.386, 12, 12),
        (0.1, 0.386, -7, 11),
        (0.1, 0.47, -7, 14),
    ]:
        for _ in range(n):
            obs, _ = env.advance([x, y, z, grip])
            np.testing.assert_allclose(
                obs["body_position"][1 - selected],
                initial["body_position"][1 - selected],
                atol=1e-4,
            )
            yield obs
    np.testing.assert_allclose(obs["body_position"][selected], [x, 0.1, 0.385], atol=0.006)


def choice():
    env = Panda()
    other = Body(0.12, [0.365, 0, 0.385], half_extents=(0.016, 0.02, 0.025), friction=0.65)
    env.reset(xy=(0.265, 0), extra_bodies=[other])
    state = env.snapshot()
    trials = [list(_place(env, state, j)) for j in range(2)]
    lens = Pinhole(W // 2 - 2, H - 58, (0.57, -0.45, 0.78), (0.315, 0.045, 0.435), fovy=27)
    camera = PandaCamera(env, camera=lens, samples=3)
    camera.configure({"blue": (0.265, 0.10), "orange": (0.365, 0.10)})
    for i, pair in enumerate(zip(*trials, strict=True)):
        canvas = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(canvas)
        for j, obs in enumerate(pair):
            left = j * (W // 2 + 2)
            label(draw, (left + W / 4, 27), ("Red to blue", "Green to orange")[j], WHITE, 30)
            canvas.paste(Image.fromarray(camera.capture(obs).rgb), (left, 58))
        yield canvas, f"{i / 25:.2f} s"


def sensors():
    env = Panda()
    env.reset(xy=(0.32, -0.015))
    lens = Pinhole(380, H - 60, (0.82, -0.18, 0.69), (0.32, 0.035, 0.455), fovy=32)
    camera = PandaCamera(env, camera=lens, samples=3)
    camera.configure({"blue": (0.32, 0.095), "orange": (0.32, -0.015)})
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[[0, 1, 2, 3, 10]] = [INK, STEEL, BLUE, GOLD, RED]
    palette[100:] = np.resize(np.array([TEAL, WHITE, (142, 112, 242)]), (156, 3))
    for i, obs in enumerate(transfer(env, env.snapshot(), 12)):
        rgb, depth, instance = camera.capture(obs)
        np.testing.assert_array_equal(depth == 0, instance == 0)
        # Keep the color scale fixed across time. Near objects are brighter.
        d = np.clip((0.84 - depth) / 0.5, 0, 1)
        ramp = np.array([INK, (49, 56, 143), (35, 158, 191), TEAL, (255, 242, 159)])
        axial = np.stack([np.interp(4 * d, np.arange(5), c) for c in ramp.T], axis=2).astype(
            "uint8"
        )
        axial[depth == 0] = INK
        canvas = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(canvas)
        for j, (pixels, name) in enumerate(
            zip((rgb, axial, palette[instance]), ("RGB", "Depth", "Instance ID"), strict=True)
        ):
            label(draw, (j * 386 + 190, 27), name, WHITE, 30)
            canvas.paste(Image.fromarray(pixels), (j * 386, 60))
        yield canvas, f"Frame {i:02d}"


class _Trace(WorldBatch):
    """Sample after each 10 ms control interval without changing the controller."""

    def step(self, *args, **kwargs):
        state = super().step(*args, **kwargs)
        self.samples.append(state)
        return state


def fill():
    targets = [40, 80, 120]
    batch = _Trace(make_station(), 3)
    batch.samples = [batch.observe()]
    final = dispense(batch, targets)
    np.testing.assert_allclose(final["tank.1.volume"] * 1e6, targets, atol=2)
    np.testing.assert_allclose(scale_ml(final), final["tank.1.volume"] * 1e6, atol=0.01)
    # Only the first 1.8 s contain visible changes. Gauges show tank inventories.
    for i in range(0, 181, 2):
        state = batch.samples[i]
        canvas = backdrop()
        draw = ImageDraw.Draw(canvas)
        for j, target in enumerate(targets):
            x = 192 + j * 384
            volume = state["tank.1.volume"][j] * 1e6
            load = scale_ml(state)[j]
            on = state["battery.0.current"][j] > 0
            label(draw, (x, 54), f"{target} mL target", WHITE, 35)
            draw.rounded_rectangle(
                (x - 108, 106, x + 108, 412), radius=12, fill=INK, outline=STEEL, width=4
            )
            draw.rectangle((x - 99, 403 - volume * 2, x + 99, 403), fill=BLUE)
            for tick in range(20, 141, 20):
                y = 403 - tick * 2
                draw.line((x - 98, y, x - 73, y), WHITE, 3)
            y = 403 - 2 * target
            draw.line((x - 121, y, x + 121, y), GOLD, 5)
            y = 403 - 2 * load
            draw.polygon([(x + 96, y), (x + 142, y - 13), (x + 142, y + 13)], fill=TEAL)
            label(draw, (x, 452), f"Scale  {load:.1f} mL", TEAL, 31)
            label(draw, (x, 506), "Pump on" if on else "Pump off", GOLD if on else STEEL, 28)
        yield canvas, f"{i / 100:.2f} s"
