# RoboPhysics

RoboPhysics is an open-source Python simulator for robots and the machines
they interact with. Model a gripper moving a payload, a button releasing a
door latch, or a robot dispensing water by reading a scale. Run one world
at a time or apply different controls to a batch of independent worlds.

The core needs only **Python 3.10+ and NumPy**. Both examples below run
without a GPU, display server, external simulator or robot hardware.

[Documentation](docs/README.md) · [Examples](docs/examples.md) · [Validation](docs/validation.md) · [Contributing](CONTRIBUTING.md)

## Install and run

With Git available, install from the public repository in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git"
python -m robophysics.fill
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The last command runs three simulated filling stations. Each robot opens
a tap and uses scale feedback to stop the pump. Look for `target_ml`,
`scale_ml` and `actual_ml` in the JSON output. For targets of 40, 80 and
120 mL, the example dispenses about 41.33, 80.41 and 120.63 mL.

See [installation options](docs/README.md#choose-an-installation) for
a pinned revision, CPU acceleration with Numba and GPU support with CUDA.

## Compare two actions in Python

The built-in `push` task starts a ball at x = 0.095 m. Leave the first
robot idle and drive the second with 2 N for 12 control intervals.

```python
from robophysics.task_config import TaskConfig
from robophysics.tasks import example

task = TaskConfig.from_dict(example("push"))
batch, description = task.build(size=2, seed=7)

for _ in range(12):
    state, reward, success = batch.step([[0.0], [2.0]])

x = batch.state_names.index("ball.0")
print(state[:, x].round(3).tolist())  # [0.095, 0.225]
print(success.tolist())               # [False, True]
```

Only the second ball is within 0.02 m of the 0.22 m target at this step.
The [task guide](docs/tasks.md) shows how to render the second world,
edit the JSON scene and record the settings needed for replay.

## What can I build?

| Goal | Start here |
| --- | --- |
| Simulate a robot from a URDF and apply joint efforts | [Articulated dynamics](docs/articulated-dynamics.md#import-a-robot-from-urdf) |
| Model grasping, contact, friction or a sliding drawer | [Rigid manipulation](docs/rigid-manipulation.md) |
| Connect switches, motors, pumps and heaters | [Reusable objects](docs/objects.md) and [functional physics](docs/functional.md) |
| Save a checkpoint and compare control strategies | [World and WorldBatch](docs/world.md) |
| Measure force, temperature, RGB, depth or instance IDs | [Sensors and cameras](docs/sensors.md) |
| Simulate rubber, cloth, paper or liquid | [Deformable materials](docs/deformable-materials.md) and [fluids](docs/fluids.md) |
| Run many independent simulations on an NVIDIA GPU | [CUDA support and limits](docs/cuda.md) |

RoboPhysics works on its own. [RoboGoGoGo and RoboScenario](docs/tasks.md#record-and-replay-with-other-applications)
can also run the same task file. The optional [Panda experiment](docs/panda-experiment.md)
combines simulation, trajectory collection and policy evaluation.

## Accuracy and limitations

Models use SI units. Check timestep, solver settings and material parameters
for your application. The [validation guide](docs/validation.md) includes
reproducible tests, comparisons with physical measurements and a known
rolling-contact discrepancy with MuJoCo at a 1 ms timestep. Simulation
results alone cannot establish how a physical robot will perform.

## Contributing and license

[Report a problem](https://github.com/RoboGoGoGo/RoboPhysics/issues) or
[contribute a fix, example or measurement](CONTRIBUTING.md).

RoboPhysics is licensed under the [Apache License 2.0](LICENSE).
The [built-in Panda model](robophysics/_panda_model.py) uses numeric parameters
from robosuite 1.5.2. See the [robosuite MIT license](LICENSE-robosuite.txt).
