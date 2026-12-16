# Shared simulation tasks

Install with `python -m pip install .` from this checkout. For CPU acceleration
use `'.[fast]'`. For CUDA use `'.[cuda]'`. Both examples ship in the wheel.
The outer JSON is a RoboGoGoGo task configuration. Its `kwargs.scene` field
contains the versioned physical model. RoboScenario can read the same file.

```python
import json
from pathlib import Path
import numpy as np
from robophysics.tasks import TaskBatch, example

task = example("push")
Path("push.json").write_text(json.dumps(task, indent=2))
batch = TaskBatch(task["kwargs"]["scene"], 64, control_hz=task["control_hz"], seed=42)
camera = batch.camera("side", *task["camera_size"])
action = np.linspace(0, 2, batch.size)[:, None]
for _ in range(12):
    state, reward, success = batch.step(action)
frame = camera.render(lane=63)
print(batch.state_names, state[-1], reward[-1], success[-1], frame.rgb.shape)
```

Set `device="cuda"` in the constructor to capture a CUDA graph. Inputs may be
NumPy arrays or CUDA tensors. State, reward and success remain on the selected
device. The leading axis is the batch size. Actions are shaped
`(size, len(batch.action_names))`. The caller owns the horizon and resets.
`batch.reset()` restarts all lanes and seeded sensor streams. Use
`batch.observe()` for the current sample and `batch.suite.sample / batch.control_hz`
for its timestamp. Render selected lanes before the next step for aligned
RGB, depth and instance IDs. Rendering runs on CPU.

## Scene format

Start with the [contact example](../robophysics/tasks_data/push.json) or
[powered station](../robophysics/tasks_data/station.json). These JSON files
contain all physical inputs. The format accepts data only. It loads no Python
plugins or remote assets.

- `format` is `robophysics.scene/1`. The default `physics_hz` is 500 and must
  be an integer multiple of `control_hz`. Each action lasts one control interval.
- `model.type` selects `station` or `assembly`. Station accepts the
  [powered tap](world.md#robot-contact-and-feedback) parameters `charge`,
  `supply`, `aperture` and `probes`. Its command is arm torque in ±0.6 N m.
- An assembly can include one fixed-base `robot` with inline `urdf` XML and
  optional `q` and `v`. Use bounded revolute or prismatic joints, fixed links
  and spherical collision geometry. Joint actions follow URDF tree traversal
  order. Commands must respect effort limits. The solver enforces position
  and speed limits. Floor height, `floor_friction` and solver `iterations`
  are optional model fields. The floor is absent unless specified.
- Assembly `objects` is an ordered list of unique names, types and optional
  constructor `params`. Supported [object factories](objects.md) include
  door, drawer, button, parallel_gripper, motor, screw_press, heater, scale,
  ball and roller_conveyor. Named `materials` set contact friction for balls,
  grippers and rollers. Drawer friction is joint resistance in newtons.
  WorldBatch [contact and circuit limitations](world.md#batch-functional-worlds-on-cpu-or-cuda)
  apply. Only the station has built-in fluid and electrical connections between
  objects. The format does not describe arbitrary circuit wiring.
- Optional `actions` append scalar controls after the robot commands. For a
  drawer named tray use
  `{"field":"tray.panel.effort","low":-5,"high":5,"unit":"N"}`.
  Provide at least one control. Boolean inputs are unsupported.
- The ordered `sensors` list defines the policy state. Each entry needs a
  unique `name` and `source`. Optional `kind` selects field, touch, wrench,
  pressure or load. The [sensor calibration](sensors.md) fields gain, bias,
  limits, noise, resolution and delay are optional. Vector channels flatten
  in row-major order with zero-based suffixes. Camera names select calibrated
  pinhole views from `scene.cameras`. Image dimensions are height then width.
- An optional `goal` selects a sensor field, target and positive tolerance.
  Reward is negative absolute error. Success means the current sample falls
  within tolerance. A passing sample can be followed by a failure. Without
  a goal the reward is zero and success is unknown.

The scene digest hashes canonical JSON. Record it with the world model ID,
control rate, seed, batch size, device and package versions. Exact replay
assumes the same execution settings. Compare across devices with tolerances.

## Load a complete task in Python

RoboPhysics owns the task settings and the recording metadata used by both
applications. A client can build the same environment with only RoboPhysics
installed. The returned description includes the exact task, action units
and bounds, sensor names, camera shapes, software versions and model hashes.

```python
from robophysics.task_config import TaskConfig
from robophysics.tasks import example

task = TaskConfig.from_dict(example("push"))
batch, description = task.build(size=2, seed=7)
state, reward, success = batch.step([[0.0], [2.0]])
print(description["state_names"], state)
```
