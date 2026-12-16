"""Render documentation videos and animated previews from a RoboPhysics checkout."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from . import materials, mechanics, robots
from .view import W, card

# The final number is the count of control or rendering intervals in each experiment.
SCENES = {
    "choice": ("Object selection", robots.choice, 92),
    "sensors": ("Camera channels", robots.sensors, 86),
    "fill": ("Scale feedback", robots.fill, 90),
    "beam": ("Elastic cantilever", materials.beam, 90),
    "cloth": ("Cloth in a gust", materials.cloth, 100),
    "wave": ("Water column", materials.wave, 100),
    "dominoes": ("Domino cascade", mechanics.dominoes, 90),
    "friction": ("Sliding friction", mechanics.friction, 80),
    "gears": ("Gear reversal", mechanics.gears, 90),
    "pendulum": ("Double pendulum", mechanics.pendulum, 100),
}


@contextmanager
def movie(path, crf):
    encoder = imageio_ffmpeg.write_frames(
        str(path),
        (W, 648),
        fps=25,
        codec="libx264",
        macro_block_size=1,
        output_params=["-crf", str(crf), "-threads", "3", "-movflags", "+faststart"],
        quality=None,
    )
    encoder.send(None)
    try:
        yield encoder
    finally:
        encoder.close()


def render(name, folder, reel):
    title, scene, intervals = SCENES[name]
    path = folder / f"{name}.mp4"
    previews = []
    with movie(path, 18) as encoder:
        for i, (image, value) in enumerate(scene()):
            frame = card(image, title, value, i / intervals)
            pixels = frame.tobytes()
            hold = 6 if i == 0 else 15 if i == intervals else 1
            for _ in range(hold):
                encoder.send(pixels)
                if reel is not None:
                    reel.send(pixels)
            if i % 2 == 0:
                previews.append(frame.resize((448, 252), Image.Resampling.LANCZOS))
        assert i == intervals
    previews[0].save(
        path.with_suffix(".webp"),
        save_all=True,
        append_images=previews[1:],
        duration=[280] + [80] * (len(previews) - 2) + [600],
        loop=0,
        quality=72,
        method=4,
    )
    print(f"{name} finished at {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=", ".join(SCENES))
    parser.add_argument("--out", type=Path, default=Path("build/gallery"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        if name not in SCENES:
            parser.error(f"Unknown scene {name}")
    full = movie(args.out / "robophysics.mp4", 23) if not args.names else nullcontext()
    with full as reel:
        for name in args.names or SCENES:
            render(name, args.out, reel)


if __name__ == "__main__":
    main()
