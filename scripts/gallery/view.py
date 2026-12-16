"""Rendering helpers for the README. All lengths in the 3D views are metres."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from robophysics.camera import Pinhole

W, H = 1152, 552
INK = (12, 21, 36)
WHITE = (235, 244, 251)
TEAL = (58, 223, 199)
GOLD = (255, 189, 82)
RED = (255, 105, 96)
BLUE = (78, 155, 253)
STEEL = (111, 142, 175)


@lru_cache
def font(size, bold):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(draw, xy, text, color=WHITE, size=32, anchor="mm", bold=True):
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def card(image, title, value, fraction):
    """Add a live measurement and a playhead, leaving the simulation unobstructed."""
    frame = Image.new("RGB", (W, 648), INK)
    frame.paste(image, (0, 0))
    draw = ImageDraw.Draw(frame)
    draw.line((0, H, W, H), (48, 71, 100), 3)
    draw.line((0, H, int(fraction * W), H), TEAL, 4)
    label(draw, (34, 600), title, size=38, anchor="lm")
    label(draw, (W - 34, 600), value, TEAL, 36, "rm")
    return frame


def backdrop():
    y, x = np.ogrid[-1 : 1 : complex(H), -1 : 1 : complex(W)]
    light = np.exp(-1.5 * x**2 - 1.3 * (y + 0.4) ** 2)
    return Image.fromarray((INK + light[:, :, None] * [24, 34, 44]).astype("uint8"))


class Stage:
    """Native rasterizer with a reference grid and projected ground shadows."""

    def __init__(self, eye, target, fovy, grid=None, floor=0.0):
        self.lens = Pinhole(W, H, eye, target, fovy=fovy, light=(-0.45, -0.7, 1))
        self.base = backdrop()
        self.floor = floor
        self.grid = grid
        if grid:
            # Intersect each pixel ray with the floor to draw a metric grid.
            y, x = np.indices((H, W))
            rays = self.lens.unproject(np.stack([x, y, np.ones_like(x)], -1)) - eye
            distance = (floor - eye[2]) / np.minimum(rays[..., 2], -1e-6)
            xy = (rays[..., :2] * distance[..., None] + eye[:2]) / grid
            width = np.clip(distance / (grid * self.lens.focal), 0.001, 0.2)
            lines = np.min(np.abs(xy - np.rint(xy)), 2)
            alpha = np.clip(1 - lines / width, 0, 1) * np.minimum(1, 0.02 / width)
            self.base = Image.fromarray(
                (np.asarray(self.base) + alpha[..., None] * 18).astype("uint8")
            )

    def render(self, geo):
        v, _, f, colors, ids = geo.pack()
        shot = self.lens.render(v, f, colors, ids)
        canvas = self.base.copy()
        if self.grid:
            shadow = v.copy()
            shadow -= (v[:, 2:3] - self.floor) * [-0.45, -0.7, 1]
            mask = Image.fromarray(self.lens._coverage(shadow, f) * 125)
            canvas.paste((1, 6, 15), (0, 0, W, H), mask.filter(ImageFilter.GaussianBlur(5)))
        canvas.paste(Image.fromarray(shot.rgb), mask=Image.fromarray(shot.instance != 0))
        return canvas
