"""Portable task configuration and recording metadata for RoboPhysics clients."""

from dataclasses import asdict, dataclass
from importlib.metadata import version

import numpy as np

from .tasks import TaskBatch


@dataclass(frozen=True)
class TaskConfig:
    """The common JSON task envelope. All robot definitions live in the scene."""

    backend: str
    task: str
    instruction: str
    kwargs: dict
    robots: tuple = ()
    control_hz: int = 20
    max_steps: int = 400
    cameras: tuple = ()
    camera_size: tuple = (128, 128)

    def __post_init__(self):
        if self.backend != "robophysics" or self.robots:
            raise ValueError("Expected robophysics with robots defined in scene.model")
        if (
            not isinstance(self.kwargs, dict)
            or not isinstance(self.kwargs.get("scene"), dict)
            or self.kwargs.keys() - {"scene", "device"}
            or self.kwargs.get("device", "cpu") not in ("cpu", "cuda")
        ):
            raise ValueError("Expected kwargs.scene and an optional cpu or cuda device")
        if len(self.camera_size) != 2 or any(
            type(n) is not int or n <= 0
            for n in (self.control_hz, self.max_steps, *self.camera_size)
        ):
            raise ValueError("Expected positive timing and camera dimensions")
        if any(
            not isinstance(k, str) or not k.strip()
            for k in (self.task, self.instruction, *self.cameras)
        ) or len(self.cameras) != len(set(self.cameras)):
            raise ValueError("Expected a task, instruction and distinct named cameras")
        available = self.kwargs["scene"].get("cameras", {})
        if not isinstance(available, dict) or set(self.cameras) - available.keys():
            raise ValueError("Camera is missing from the physical scene")

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        for key in ("cameras", "camera_size", "robots"):
            if key in data:
                if not isinstance(data[key], (list, tuple)):
                    raise ValueError(f"Expected a list for {key}")
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self):
        return asdict(self)

    def build(self, size=1, *, seed=0, fused=False, dynamics=None):
        """Return a fresh batch and its serializable environment description."""
        from .experiments import ExperimentBatch

        solver = (
            ExperimentBatch
            if self.kwargs["scene"].get("format") == "robophysics.experiment/1"
            else TaskBatch
        )
        if dynamics is not None and (solver is not TaskBatch or not isinstance(dynamics, dict)):
            raise ValueError("Lane dynamics require a world task and a parameter mapping")
        if fused and solver is not TaskBatch:
            raise ValueError("Fused contact requires a world task")
        batch = solver(
            self.kwargs["scene"],
            size,
            control_hz=self.control_hz,
            device=self.kwargs.get("device", "cpu"),
            seed=seed,
            **({"dynamics": dynamics} if dynamics is not None else {}),
            **({"fused": True} if fused else {}),
        )
        runtime = {"numpy": np.__version__}
        if fused:
            runtime["triton"] = version("triton")
        if batch.device == "cuda":
            runtime["torch"] = version("torch")
        return batch, {
            **(
                {
                    "dynamics": {k: np.asarray(v).tolist() for k, v in dynamics.items()},
                    "lane_models": batch.world.lane_ids,
                }
                if dynamics is not None
                else {}
            ),
            "config": self.to_dict(),
            "backend_version": version("robophysics"),
            "state_names": batch.state_names,
            "action_names": batch.action_names,
            "action_low": batch.low,
            "action_high": batch.high,
            "action_semantics": {"representation": "physical controls", "units": list(batch.units)},
            "camera_shapes": dict.fromkeys(self.cameras, (*self.camera_size, 3)),
            "runtime_versions": runtime,
            "task_metadata": {
                "scene_sha256": batch.scene_id,
                "model_id": batch.model_id,
                "device": batch.device,
                "goal": batch.goal,
            },
        }


def host(value):
    """Convert a device result to a NumPy array at the recording boundary."""
    return value.cpu().numpy() if hasattr(value, "cpu") else value
