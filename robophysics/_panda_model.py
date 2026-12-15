"""Self-contained nine-axis simulation model in SI units.

The numeric link constants follow the robosuite 1.5.2 Panda arm and Panda
gripper descriptions for compatibility with recorded trajectories. See
LICENSE-robosuite.txt. These lumped inertias are simulation parameters.
"""

import numpy as np

from .arm import Arm, _quat_matrix
from .articulation import Articulation


def panda_model():
    """Build independent arrays for each environment, including the welded frames."""
    links = (
        "world",
        "base",
        *(f"link{i}" for i in range(8)),
        "right_hand",
        "right_gripper",
        "eef",
        "leftfinger",
        "finger_joint1_tip",
        "rightfinger",
        "finger_joint2_tip",
    )
    joints = (*(f"joint{i}" for i in range(1, 8)), "finger_joint1", "finger_joint2")
    parent = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 13, 11, 15], np.int32)
    joint = np.full(len(links), -1, dtype=np.int32)
    joint[3:10] = np.arange(7)
    joint[[13, 15]] = [7, 8]
    offset = np.zeros((len(links), 3))
    offset[3, 2] = 0.333
    offset[5, 1] = -0.316
    offset[6, 0] = 0.0825
    offset[7] = [-0.0825, 0.384, 0]
    offset[9, 0] = 0.088
    offset[10:, 2] = [0.1065, 0, 0.097, 0.0524, 0.056, 0.0524, 0.056]
    offset[[14, 16], 1] = [0.0085, -0.0085]

    def rotation(q):
        return _quat_matrix(np.array(q) / np.linalg.norm(q))

    turn = rotation([0.707107, 0.707107, 0, 0])
    twist = rotation([0.707107, 0, 0, 0.707107])
    frames = np.repeat(np.eye(3)[None], len(links), axis=0)
    frames[[4, 7]] = turn.T
    frames[[5, 6, 8, 9]] = turn
    frames[10] = rotation([0.924, 0, 0, -0.383])
    frames[11] = twist.T
    frames[[13, 15]] = twist

    com = np.zeros_like(offset)
    com[2:10] = [
        [0, 0, 0.05],
        [0, 0, -0.07],
        [0, -0.1, 0],
        [0.04, 0, -0.05],
        [-0.04, 0.05, 0],
        [0, 0, -0.15],
        [0.06, 0, 0],
        [0, 0, 0.08],
    ]
    com[[11, 12, 13, 15], 2] = [0.17, 0.097, 0.05, 0.05]
    mass = np.array([0, 0, 4, 3, 3, 2, 2, 2, 1.5, 0.5, 0.5, 0.3, 0, 0.1, 0.01, 0.1, 0.01])
    inertia = np.zeros((len(links), 3, 3))
    inertia[2:11] = np.array([0.4, 0.3, 0.3, 0.2, 0.2, 0.2, 0.1, 0.05, 0.05])[
        :, None, None
    ] * np.eye(3)
    inertia[11] = (turn * np.array([0.09, 0.07, 0.05])) @ turn.T
    inertia[[13, 15]] = np.diag([0.01, 0.01, 0.005])
    inertia[[14, 16]] = np.eye(3) * 0.01
    slide = np.arange(9) >= 7
    axis = np.eye(3)[np.where(slide, 1, 2)]
    arm = Arm(
        parent,
        joint,
        offset,
        frames,
        axis,
        com,
        inertia,
        mass,
        slide.astype(float),
        np.array([0.1] * 5 + [0.01] * 2 + [100.0, 100.0]),
        np.array([0.0, 0.0, -9.81]),
        slide,
    )
    limits = np.array(
        [
            [-2.8973, 2.8973],
            [-1.7628, 1.7628],
            [-2.8973, 2.8973],
            [-3.0718, -0.0698],
            [-2.8973, 2.8973],
            [-0.0175, 3.7525],
            [-2.8973, 2.8973],
            [0.0, 0.04],
            [-0.04, 0.0],
        ]
    )
    return Articulation(arm, links, joints, limits, slide.astype(float))
