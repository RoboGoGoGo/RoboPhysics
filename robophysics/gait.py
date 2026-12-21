"""Foot placement and joint targets for the RoboAssets robot dog."""

import numpy as np


def goal(t, state, feedback):
    k = np.array([-1, -1, 1, 1])
    side = np.array([-1, 1, -1, 1])
    phase = t * np.pi * 3 + np.array([0, np.pi, np.pi, 0])
    ramp = min(t * 4, 1.0)
    dy = 0.044 * np.sin(phase) * ramp
    h = 0.409 - 0.037 * np.maximum(0, -np.cos(phase)) * ramp
    roll = np.zeros(4)
    if feedback:
        tilt = state["arm.base_rotation"][2, :2]
        # Shorten the high-side stance legs and damp lateral motion.
        h -= np.clip(0.10 * side * tilt[0] + 0.16 * k * tilt[1], -0.014, 0.014)
        # Mirrored abduction axes. Place the feet toward the lateral velocity.
        x = state["arm.q"][0]
        roll[:] = side * np.clip(
            0.14 * tilt[0] + 0.032 * state["arm.v"][0] + 0.12 * x, -0.065, 0.065
        )
        frame = state["arm.base_rotation"]
        yaw = np.arctan2(frame[1, 0], frame[0, 0])
        dy *= 1 + side * np.clip(0.85 * yaw + 0.7 * x + 0.015 * state["arm.v"][3], -0.5, 0.5)
    return leg_angles(h, dy, roll)


def leg_angles(h, dy, roll):
    k = np.array([-1, -1, 1, 1])
    a = np.hypot(0.105, 0.19)
    b = np.hypot(0.105, 0.219)
    d = k * np.arccos(np.clip((h * h + dy * dy - a * a - b * b) / (2 * a * b), -1.0, 1.0))
    hip = (
        np.arctan2(dy, h)
        - np.arctan2(b * np.sin(d), a + b * np.cos(d))
        - np.arctan2(-k * 0.105, 0.19)
    )
    knee = d - np.arctan2(k * 0.105, 0.219) + np.arctan2(-k * 0.105, 0.19)
    return np.stack((roll, hip, knee), axis=-1).ravel()
