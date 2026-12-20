"""Batched feedback collection with independent failure and recovery histories."""

import numpy as np

from .task_config import TaskConfig
from .tasks import example

STAGES = ("grasp", "raise", "hold", "lower", "release", "recover", "done", "failed")
PADS = ("probe.0", "probe.1")


def lift_worlds(
    size, *, device="cpu", seed=37, friction=(0.45, 1.25), stiffness=7500.0, patch_radius=0.005
):
    """Compliant bilateral grippers, independently randomized payloads and friction."""
    spec = example("team_lift")
    spec["kwargs"]["device"] = device
    m = spec["kwargs"]["scene"]["model"]
    m["team"]["pad_compliance"] = {
        "stiffness": stiffness,
        "damping": 15.0,
        "patch_radius": patch_radius,
    }
    rng = np.random.default_rng(seed)
    dynamics = {
        "body_density": rng.uniform(0.8, 1.45, size),
        "link_density": rng.uniform(0.9, 1.1, size),
        "friction_scale": rng.uniform(*friction, size),
    }
    task, meta = TaskConfig.from_dict(spec).build(
        size, seed=seed, dynamics=dynamics, fused=device == "cuda"
    )
    return task.world, meta


class LiftCycles:
    """Target 127 mm, dwell, lower, open and repeat at 25 Hz. No lane resets."""

    def __init__(self, world, *, cycles=3, retries=2, weak_first=None):
        if type(cycles) is not int or cycles < 1 or type(retries) is not int or retries < 0:
            raise ValueError("Expected positive cycle count and nonnegative retry budget")
        self.world = world
        self.cycles = cycles
        self.limit = retries
        self.stride = round(0.04 / world.dt)
        self.obs = world.observe()
        if (
            self.stride < 1
            or abs(self.stride * world.dt - 0.04) > 1.0e-10
            or self.obs["arm.q"].shape != (world.size, 4)
        ):
            raise ValueError("Expected cooperative lift at a multiple of 25 Hz")
        if weak_first is None:
            weak_first = np.zeros(world.size, bool)
        weak = np.asarray(weak_first)
        if weak.shape != (world.size,) or weak.dtype.kind != "b":
            raise ValueError("Expected one Boolean per world")
        self.weak = world._array(weak)
        z = world._array(np.zeros(world.size, dtype=np.int64))
        self.phase = self.age = self.retries = self.completed = self.errors = z

    @property
    def max_steps(self):
        # Per attempt: 8 grasp + 14 raise + 5 hold + 14 lower + 9 release + 15 recovery.
        return self.cycles * (self.limit + 1) * 65

    def step(self):
        """Return interval labels and action. obs is updated to the post-action state."""
        xp = self.world._xp
        p = self.phase
        valid = p < 6
        weak = self.weak & (self.completed == 0) & (self.errors == 0)
        q = self.obs["arm.q"]
        zero = q[:, 0] * 0.0
        # Ramp the target to avoid the 0.4 m/s velocity stop at takeoff.
        # Correct residual slip from measured crate height at the top.
        height = self.obs["body.0.position"][:, 2]
        trim = xp.clip((0.127 - height) * 0.65, -0.005, 0.010)
        up = xp.minimum(0.099 + trim, 0.006 + 0.012 * (self.age + 1))
        down = xp.clip(0.099 - 0.012 * (self.age + 1), 0.004, 0.099)
        lift = xp.where(
            p == 1, up, xp.where(p == 2, 0.099 + trim, xp.where(p == 3, down, zero + 0.005))
        )
        squeeze = xp.where(
            p >= 4,
            zero,
            xp.where(weak, zero + 0.030, zero + 0.047 + xp.clip(self.errors * 0.0025, 0.0, 0.005)),
        )
        cmd = xp.stack([lift, squeeze, lift, squeeze], 1)
        obs, forces = self.world.step_forces(PADS, {"arm.target_q": cmd}, steps=self.stride)
        pad = xp.stack([forces[k] for k in PADS], 1)
        z = obs["body.0.position"][:, 2]
        q = obs["arm.q"]
        loaded = (pad[:, 0, 0] < -1.0) & (pad[:, 1, 0] > 1.0)
        high = (abs(z - 0.127) <= 0.007) & loaded
        low = (abs(z - 0.036) < 0.002) & (q[:, 0] < 0.004) & (q[:, 2] < 0.004)
        open_pad = (q[:, 1] < 0.002) & (q[:, 3] < 0.002)
        age = self.age + 1
        success = (p == 4) & low & open_pad & (age >= 6)
        advance = (
            ((p == 0) & loaded & (age >= 5))
            | ((p == 1) & high & (age >= 8))
            | ((p == 2) & high & (age >= 5))
            | ((p == 3) & low)
        )
        miss = (
            (
                (p == 0) & (age >= 8)
                | (p == 1) & ((age >= 14) | ~loaded)
                | (p == 2) & ~high
                | (p == 3) & ((age >= 14) | ~loaded)
                | (p == 4) & (age >= 9)
            )
            & ~advance
            & ~success
        )
        again = (p == 5) & low & open_pad
        failed = (miss & (self.retries >= self.limit)) | ((p == 5) & (age >= 15) & ~again)
        stage = xp.where(advance, p + 1, p)
        stage = xp.where(miss, p * 0 + 5, stage)
        stage = xp.where(again | success, p * 0, stage)
        stage = xp.where(success & (self.completed + 1 >= self.cycles), p * 0 + 6, stage)
        stage = xp.where(failed, p * 0 + 7, stage)
        result = {
            "action": cmd,
            "force_N": pad,
            "phase": p,
            "valid": valid,
            "cycle": self.completed,
            "retry": self.retries,
            "weak_grasp": weak & (p == 0),
            "miss": miss,
            "placed": success,
            "terminal": valid & (stage >= 6),
            "failed": failed,
        }
        self.age = xp.where(stage == p, age, p * 0)
        self.phase = stage
        self.completed = self.completed + success
        self.retries = xp.where(success, p * 0, self.retries + miss)
        self.errors = self.errors + miss
        self.obs = obs
        return result
