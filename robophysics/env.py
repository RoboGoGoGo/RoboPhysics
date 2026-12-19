"""Single-world episode interface to the same scenes used for batch collection."""

from copy import deepcopy

import numpy as np

from .task_config import host


class TaskEnv:
    """One action vector in, one NumPy observation and scalar outcomes out.

    By default the goal is evaluated at every sample, including after a transient
    success. Opt into stopping at the first hit with terminate_on_success.
    """

    def __init__(self, config, *, seed=0, terminate_on_success=False):
        if type(terminate_on_success) is not bool:
            raise ValueError("Expected a boolean termination mode")
        self.config = deepcopy(config)
        self.terminate_on_success = terminate_on_success
        self._build(seed)

    def _build(self, seed):
        self.batch, self.spec = self.config.build(seed=seed)
        self.seed = seed
        self._cameras = {}
        self._done = False

    def _info(self, success):
        step = self.batch.sample
        return {"step": step, "time": step / self.config.control_hz, "success": success}

    def reset(self, *, seed=None):
        """Restart the simulation and its sensor streams. A new seed rebuilds the model."""
        if seed is not None and (type(seed) is not int or seed != self.seed):
            self._build(seed)
        self._done = False
        return host(self.batch.reset())[0].copy(), self._info(None)

    def step(self, action):
        """Return observation, reward, terminated, truncated, info."""
        if self._done:
            raise RuntimeError("Episode ended. Call reset() before stepping again")
        state, reward, hits = self.batch.step(np.asarray(action)[None])
        success = None if hits is None else bool(hits[0])
        terminated = self.terminate_on_success and success is True
        truncated = self.batch.sample >= self.config.max_steps and not terminated
        self._done = terminated or truncated
        return host(state)[0].copy(), float(reward[0]), terminated, truncated, self._info(success)

    def render(self, camera=None, *, lighting="flat"):
        """Read synchronized RGB, axial depth and instance IDs without advancing time."""
        if camera is None and self.config.cameras:
            camera = self.config.cameras[0]
        if camera not in self.config.cameras:
            raise ValueError("Select a camera declared in the task")
        key = (camera, lighting)
        if key not in self._cameras:
            self._cameras[key] = self.batch.camera(
                camera, *self.config.camera_size, lighting=lighting
            )
        return self._cameras[key].render(lane=0)
