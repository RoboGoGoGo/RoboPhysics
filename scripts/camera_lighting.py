"""Save a matched Panda camera pair. Run with python -m scripts.camera_lighting OUTPUT.png."""

import argparse

import numpy as np
from PIL import Image

from robophysics.camera import Pinhole
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.rigid import Body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    env = Panda()
    obs = env.reset(
        xy=(0.265, 0),
        extra_bodies=[Body(0.12, [0.38, 0.075, 0.385], half_extents=[0.023, 0.022, 0.025])],
    )
    frames = []
    for mode in ("flat", "studio"):
        lens = Pinhole(
            640,
            480,
            (0.78, -0.87, 0.74),
            (0.22, 0, 0.39),
            fovy=43,
            light=(-0.75, -0.45, 1),
            lighting=mode,
        )
        sensor = PandaCamera(env, camera=lens, samples=3)
        sensor.configure({"blue": [0.215, 0.105], "orange": [0.36, -0.10]})
        frames.append(sensor.capture(obs))
    flat, studio = frames
    np.testing.assert_array_equal(flat.depth, studio.depth)
    np.testing.assert_array_equal(flat.instance, studio.instance)
    Image.fromarray(np.hstack([flat.rgb, studio.rgb])).save(args.output)


if __name__ == "__main__":
    main()
