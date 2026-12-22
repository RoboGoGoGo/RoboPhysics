# RoboPhysics documentation

[Browse all 140 simulations](gallery.md) to find a task by its physical model. Each preview links to the JSON definition used by the engine. To compare two runs before installing anything, watch the [soft grasp and powered tap](../README.md#compare-two-runs) or [robot recordings](../README.md#robot-recordings).

The [ten-clip reel](../README.md#video-gallery) covers contact, mechanisms, materials and fluids. You can [inspect the recordings in Studio](../README.md#interactive-3d-viewer) or [render the clips locally](../README.md#render-the-videos).

Start with the [two-world push example](../README.md#compare-two-actions-in-python)
to see how actions affect the same scene. For a feedback controller, run
[the filling station](examples.md#run-a-robot-with-a-powered-tap-and-a-scale).
Both examples ship with the Python package.

## Choose an installation

Use Python 3.10 or newer and Git. Run one of the following commands in an
[activated virtual environment](../README.md#install-and-run).

**Core CPU package** — NumPy 1.24 or newer is the only runtime dependency.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git"
```

**Accelerated CPU** — Install Numba and SciPy for the compiled kernels.
Allow time for compilation on the first run.

```sh
python -m pip install "robophysics[fast] @ git+https://github.com/RoboGoGoGo/RoboPhysics.git"
```

**CUDA** — On Linux with a supported NVIDIA GPU and driver, install PyTorch
and Triton through the CUDA extra. This example runs the filling station on the GPU.

```sh
python -m pip install "robophysics[cuda] @ git+https://github.com/RoboGoGoGo/RoboPhysics.git"
python -m robophysics.fill --device cuda
```

Choose the device explicitly. [Batched worlds](world.md#batch-functional-worlds-on-cpu-or-cuda)
and [selected solvers](cuda.md) support CUDA. Rendering runs on CPU.
For benchmarks that compare both backends, install `[fast,cuda]`.

**Reproducible installation** — Pin the Git commit to keep the simulator
source fixed. This example selects RoboPhysics 0.2.1.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git@f1aaf3dd4203e03840d701dd178e1fe19469f3c6"
```

Record Python and dependency versions, the scene, seed, timestep, device
and solver settings with your run. Use a [source checkout](../CONTRIBUTING.md#local-setup)
for the tests, benchmarks and experiment scripts. The [package configuration](../pyproject.toml)
lists all extras, including `panda` for the compiled Panda model and
`validation` for optional external comparisons.

## Choose an API

| Starting point | Use it when you want to… |
| --- | --- |
| [TaskConfig and TaskBatch](tasks.md) | Load a JSON task, step a batch and read state, rewards and success flags. |
| [World](world.md) | Simulate robots and machines with [deformable surfaces and liquid](world.md#robots-deformable-materials-and-liquid). Restore the full scene from a checkpoint. |
| [WorldBatch](world.md#batch-functional-worlds-on-cpu-or-cuda) | Apply different inputs to copies of a supported machine on CPU or CUDA. |
| [Objects](objects.md) | Assemble a door, gripper, conveyor or powered mechanism from reusable parts. |
| [Functional physics](functional.md) | Connect mechanical, electrical, thermal and hydraulic components. |
| [Sensors](sensors.md) | Model a sensor with bias, noise or delay, or capture RGB, depth and instance masks. |

## Explore the solvers

- [Articulated dynamics](articulated-dynamics.md) covers robot import, joint trajectories and torque measurements.
- [Calibration and variation](calibration.md) covers fitting passive loads and sampling physical parameters.
- [Rigid manipulation](rigid-manipulation.md) describes contacts, moving solids, gears, range sensing and Panda gripper geometry.
- [Elastic bodies under load](elastic-bodies.md) compares grip forces, beam bending and vibration modes.
- [Heat conduction](conduction.md) covers layered materials, thermal contact and bending of bonded strips.
- [Vibrations and drives](oscillator.md) checks absorber tuning, motor speed and energy balance.
- [Dry grains](grains.md) covers friction, rolling, reaction impulses and contact resolution.
- [Elastic solids, cloth and paper](deformable-materials.md) covers material laws, sheet contact and mesh sensitivity.
- [Fluid simulation](fluids.md) compares prescribed currents, periodic grids and moving liquid surfaces.
- [CUDA simulation](cuda.md) lists supported workloads, device state, stability checks and measured throughput.

## Reproduce an experiment

- [Validation](validation.md) includes quick checks, endurance runs, held-out data, CPU and GPU comparisons and known limits.
- [Record and replay a task](tasks.md#record-and-replay-with-other-applications) with RoboGoGoGo or RoboScenario.
- [Contribute](../CONTRIBUTING.md) a reproducer, test, model or documentation change.
