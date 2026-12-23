# RoboPhysics

**RoboPhysics is an open-source Python physics engine for building 3D simulations of robots interacting with machines, materials and one another.** Load a robot from URDF, connect a motor to a pump or give two robots a shared load. The engine computes how forces pass through joints, contacts and deformable bodies as the scene moves.

[**Install**](#install-and-run) · [**First simulation**](#compare-two-actions-in-python) · [**Browse 140 scenes**](docs/gallery.md) · [**Videos**](#video-gallery) · [**Offline replays**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/replays.zip) · [**Python API**](docs/README.md#choose-an-api)

| [Two robots, one crate](#shared-robot-worlds) | [Motor and transmission](docs/gallery.md#electric-drives) | [Water relay](docs/gallery.md#liquid) |
| :---: | :---: | :---: |
| [![Two quadrupeds pushing the same crate](robophysics/viewer_data/previews/team_push.jpg)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/team_push.mp4) | [![The driven shaft and load arm of a flexible servo](robophysics/viewer_data/previews/servo.jpg)](robophysics/tasks_data/servo.json) | [![Two floats in an acrylic tank](robophysics/viewer_data/previews/relay.jpg)](robophysics/tasks_data/relay.json) |
| Change one gait and measure how far the crate turns. | Vary speed feedback and watch the load overshoot its target. | Drive one slider and measure the impulse the water delivers to the other. |

The core runs headlessly with Python 3.10+ and NumPy. Use the same initial state to compare commands in [independent worlds](#batch-simulation-and-cuda), inspect contact forces in [Studio](#interactive-3d-viewer) or [record paired episodes](#generate-robot-training-data) with calibrated images and actions.

**Build a simulation** · [Robots](#bring-your-own-robot) · [Manipulation](#run-a-manipulation-episode) · [Machines](#build-a-machine) · [Sensors](#sensors-and-cameras) · [Materials](#materials-and-fluids) · [GPU rendering](#detailed-gpu-rendering-with-robographics)

**Run and evaluate** · [CUDA](#batch-simulation-and-cuda) · [Performance](#performance) · [Validation](#accuracy-and-limits) · [Replay](#record-and-replay-experiments) · [Contribute](#contributing)

## Compare two runs

Each clip follows two simulations from the same starting state. The clock shows simulated time. Select a preview to watch the full-size MP4 in slow motion.

| [**Lifting a soft pad**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/forcehold.mp4) | [**Closing a powered tap**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/station.mp4) |
| :--- | :--- |
| [![A fixed gap leaves the pad on the support while force feedback lifts it](docs/videos/forcehold.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/forcehold.mp4) | [![Two valve drives reverse after 400 ms and the weaker drive takes longer to stop the flow](docs/videos/station.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/station.mp4) |
| Both grips reach **1.99 N per jaw**. During the 80 ms pause, the pad relaxes. Holding the gap fixed leaves it on the support. Force feedback closes the gap another 1.90 mm and lifts it **37.88 mm**. | Both torque commands reverse at **400 ms**. The weaker drive opens the valve more slowly but also takes longer to close it. The scale settles at **40.51 mL** with the stronger drive and **44.22 mL** with the weaker one. |
| [Compare five materials and three friction settings](docs/grip.md) | [Inspect the station](robophysics/tasks_data/station.json) · [Try scale feedback](#run-a-robot-with-a-powered-tap-and-a-scale) |

To inspect the individual forces, open `forcehold.html` or `station.html` from the [offline replays](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/replays.zip). The soft grasp uses prescribed jaw motion. The tap uses a spring scale whose reading lags the inflow.

## Shared robot worlds

[**Watch the quadrupeds push**](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/team_push.mp4) · [**Compare all four gait settings**](docs/team-push.json) · [**Build a team from URDFs**](docs/world.md#shared-robots)

Either quadruped can push the crate past 300 mm in three seconds. Only the pair reaches that distance while keeping the crate within 10° of its initial heading. After starting [Studio](#interactive-3d-viewer), open [Quadruped crate push](http://localhost:8767/scene/team_push) and select **Disable right gait** to compare the two trajectories.

| Both walking | Right gait off |
| --- | --- |
| ![Two RoboAssets dogs push a marked crate straight ahead](docs/team_push-1.jpg) | ![The left dog turns the crate as the other dog stands still](docs/team_push-2.jpg) |
| 358.6 mm forward, −0.98° yaw | 345.9 mm forward, +28.60° yaw |

[Open the robot collection](http://localhost:8767/#group=Robots) after starting [Studio](#interactive-3d-viewer). Each example runs on the CPU with the [RoboAssets robot models](https://github.com/RoboGoGoGo/RoboAssets/blob/main/docs/lab-models.md#catalog-robots) included in the package.

| [Panda reach](http://localhost:8767/scene/panda_reach) | [SCARA transfer](http://localhost:8767/scene/scara_transfer) |
| --- | --- |
| ![Panda arm at its carry pose](docs/panda_reach-1.jpg) | ![SCARA with the quill retracted at the transfer pose](docs/scara_transfer-1.jpg) |
| Try a half reach and watch the error in joint 3. | Retract the quill before rotating the empty jaws. Compare with holding the initial pose. |

These two arm trials track poses without a payload. [Control inputs and scoring](docs/tasks.md#catalog-robots) describe the three simulations.

### Robot recordings

| Watch a simulation | What to look for |
| --- | --- |
| [Shared lift](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/team_lift.mp4) | Both pads must maintain contact. Compare the wrist loads in [team_lift](robophysics/tasks_data/team_lift.json) when one pad stays open. |
| [Point and finite contacts](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/contact-patches.mp4) | A box can twist between point contacts. [A 5 mm contact patch](https://github.com/RoboGoGoGo/RoboGraphics/blob/main/docs/training.md#compare-contact-assumptions) resists that rotation. |
| [Stair approach](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/stairs.mp4) | Follow the quadruped after a lateral push. [Repeat the terrain trials](docs/robotics-readiness.md#terrain-trials) on slopes, steps or uneven ground. |
| [Eight quadrupeds](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/quadrupeds.mp4) | Each robot has a floating base and independent foot contacts. [Compare independent gaits](docs/robotics-readiness.md#flight-recovery-and-batched-gaits) with [32 robots pushing a shared load](docs/robotics-readiness.md#shared-populations). |

[RoboGraphics](https://github.com/RoboGoGoGo/RoboGraphics) renders these recordings from RoboPhysics simulations. See the [robotics assessment](docs/robotics-readiness.md) for measured results and limitations, or [fit an elastic drive](docs/calibration.md#motor-and-robot-recordings) and evaluate recorded torques and foot loads.

## Models and images

[**Browse all 140 scenes in 15 groups**](docs/gallery.md) · [**RoboAssets library**](https://github.com/RoboGoGoGo/RoboAssets/blob/main/docs/lab-models.md) · [**Recorded frame numbers**](robophysics/viewer_data/previews/frames.json)

RoboPhysics bundles 33 world models and the geometry for 107 specialized experiments. The [scene gallery](docs/gallery.md) pairs a path-traced image of each recorded simulation with its task JSON. Both ship with the Python package for offline use.

| [Cable guides](docs/gallery.md#cables) | [Fabric](docs/gallery.md#fabric) | [Pneumatics](docs/gallery.md#pneumatics) |
| :---: | :---: | :---: |
| [![A cable routed around guides](robophysics/viewer_data/previews/route.jpg)](robophysics/tasks_data/route.json) | [![A fabric hammock supporting a load](robophysics/viewer_data/previews/hammock.jpg)](robophysics/tasks_data/hammock.json) | [![A pneumatic clamp](robophysics/viewer_data/previews/airclamp.jpg)](robophysics/tasks_data/airclamp.json) |

The simulation supplies link poses, deforming surfaces and particle positions. Studio adds fitted hardware and surface finishes for display. Select **Collisions** or **Mesh** to see the underlying geometry. The extra hardware stays out of contact calculations and calibrated camera observations.

To follow a load through several materials, [press a cloth-covered pad](docs/deformable-materials.md#shared-material-steps) and compare the probe force with the loads on the stitches. To explore how friction affects motion, [fit rolling and spinning resistance](docs/calibration.md#sphere-coast).

## Video gallery

[Grip and tap comparisons](#compare-two-runs) · [Robot recordings](#robot-recordings) · [**Watch ten simulations in 45 seconds**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/robophysics.mp4) · [Render them locally](#render-the-videos)

Select a preview below for a full-size MP4 from the ten-clip reel.
Some play in slow motion to make fast contacts and deformations easier to see.

| [**Object selection**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/choice.mp4) | [**Camera channels**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/sensors.mp4) |
| --- | --- |
| [![Two grippers lift different blocks from identical starting layouts](docs/videos/choice.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/choice.mp4) | [![A gripper lifts a block in synchronized color, depth and instance views](docs/videos/sensors.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/sensors.mp4) |
| Two scripted trials start from one snapshot. Watch the unselected block stay put. | The same grasp in RGB, depth and instance IDs. Brighter depth pixels are closer to the camera. |

| [**Domino cascade**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/dominoes.mp4) | [**Sliding friction**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/friction.mp4) |
| --- | --- |
| [![Eleven blocks tip in sequence and change from teal to red](docs/videos/dominoes.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/dominoes.mp4) | [![Three blocks leave trails of different lengths as they slide to a stop](docs/videos/friction.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/friction.mp4) |
| Only the first block gets a push. Each block turns red when it tips past 30°. | All three blocks start at 1.4 m/s. Increasing friction cuts the stopping distance from 50 cm to 15 cm. |

| [**Cloth in a gust**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/cloth.mp4) | [**Elastic cantilever**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/beam.mp4) |
| --- | --- |
| [![A checked sheet pinned at four points billows and falls back](docs/videos/cloth.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/cloth.mp4) | [![The free end of a clamped beam oscillates above and below its starting height](docs/videos/beam.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/beam.mp4) |
| A 4.5 m/s gust lifts the sheet. Follow the gold hem after the wind stops. | The beam starts with a downward velocity. The readout tracks the gold tip’s deflection in millimeters. |

| [**Water column**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/wave.mp4) | [**Scale feedback**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/fill.mp4) |
| --- | --- |
| [![A column collapses and a wave travels to the opposite wall](docs/videos/wave.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/wave.mp4) | [![Three pumps shut off at different times as their tanks fill](docs/videos/fill.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/fill.mp4) |
| Follow 5,120 liquid particles over 360 ms. Faster particles appear lighter. | The blue level shows actual volume. The teal scale reading lags behind as the controller fills each tank to the gold mark. |

| [**Gear reversal**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/gears.mp4) | [**Double pendulum**](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/pendulum.mp4) |
| --- | --- |
| [![Three coupled gears slow down and reverse together](docs/videos/gears.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/gears.mp4) | [![Two nearly identical pendulums trace diverging paths](docs/videos/pendulum.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/pendulum.mp4) |
| The middle gear turns twice as fast as the input in the opposite direction. The solver couples the hinge angles. The teeth illustrate the ratios. | Start the elbows just 1° apart. After 4.5 seconds of free motion, the tips are 46.7 cm apart. |

## What can I simulate?

[Eight simulated inspection dogs](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/quadrupeds.mp4) run in parallel with floating bases and independent foot contacts. See the [robotics readiness audit](docs/robotics-readiness.md) for the measured results, current solver limits and comparisons with Alloy and RaiSim.

| System | What you can change | What you can observe |
| --- | --- | --- |
| [Fixed and floating robots](#bring-your-own-robot) | URDF geometry, joint drives, mimic joints and closed chains | Base motion, joint state and contact impulses |
| [Grippers and suction cups](docs/world.md#suction-and-contact-layers) | Pad friction, compliance, cup pressure and rim geometry | Slip, spin resistance and seal loss on flat or spherical payloads |
| [Series elastic actuators](docs/world.md#voltage-driven-elastic-actuators) | Drive voltage, winding resistance and transmission stiffness | Motor current, winding temperature and transmitted effort |
| Mechanisms | Hinges, slides, gears, racks, springs, latches and lead screws | Travel, speed, load and release conditions |
| Powered machines | Battery charge, motor load, switches, resistance and heat transfer | Voltage, current, shaft motion and temperature |
| Water systems | Valve opening, pump drive, supply level and tank mounting | Flow, pressure, water inventory and scale readings |
| [Pneumatics](docs/pneumatics.md) | Valve opening, wall heat, cylinder loading and stroke | Gas inventory, pressure, temperature, piston motion and end-stop impulses |
| Deformable materials | Elastic parameters, mesh resolution, sheet stiffness and plastic yield | Displacement, reaction forces, folds, permanent deformation and broken bonds |
| Fluids | Flow velocity, viscosity, grid size and moving boundaries | Velocity fields, liquid fronts and reaction impulses |

Models use SI units. You can build a single interactive world, compare
controllers from a checkpoint, or collect batches of sensor observations
for learning and evaluation. The solvers have different contact and
coupling limits, summarized [below](#batch-simulation-and-cuda).

## Install and run

Use Python 3.10 or newer and Git. These commands create a virtual
environment, install directly from GitHub and run a feedback controller.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git"
python -m robophysics.fill
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The only required runtime dependency is NumPy 1.24 or newer. The examples
include their robot definitions and run without a display, external
simulator or physical robot.

The last command runs three robots with different fill targets. Compare
`scale_ml` with `actual_ml` in the JSON output to see how closely each
simulated scale tracks the water in its cup.

| Target | Final scale reading | Water delivered |
| ---: | ---: | ---: |
| 40 mL | 41.33 mL | 41.33 mL |
| 80 mL | 80.41 mL | 80.41 mL |
| 120 mL | 120.63 mL | 120.63 mL |

### Installation options

For an editable install with compiled CPU kernels, clone the repository.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git
cd RoboPhysics
python -m pip install -e '.[fast]'
```

| Install from the checkout | Use case | Additional packages |
| --- | --- | --- |
| `python -m pip install -e .` | Core simulation, tasks and native cameras | NumPy |
| `python -m pip install -e '.[fast]'` | CPU kernels and benchmarks | Numba, SciPy |
| `python -m pip install -e '.[cuda]'` | Supported GPU workloads on Linux with NVIDIA hardware | PyTorch, Triton |
| `python -m pip install -e '.[panda]'` | Compiled Panda experiments | NumPy 1.26.x, Numba, SciPy |
| `python -m pip install -e '.[fast,validation]'` | External comparisons and measurement checks | Numba, SciPy, MuJoCo, PyBullet, PyMuPDF |

For a repeatable installation, append a commit to the Git URL. This
selects the simulator source for version 0.2.1. Record dependency versions
alongside your experiment.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git@dcf013cfd8f80b8d7cd07c284fcc04007c5f4f09"
```

## Generate robot training data

For vision-language-action (VLA) research, record paired episodes with
instructions, calibrated images, actions and outcomes. To collect longer
sequences, [retry a missed grasp, hold the crate and return it](docs/robotics-readiness.md#repeated-grasp-and-release).

### New physics for each episode

`simulate` builds a fresh model and runs two controls from one shared reset.
Change `seed` to vary the start and dynamics. Use `reset=False` to hold
poses fixed or `dynamics=False` to vary placement alone. The camera and
lighting stay fixed. The two lanes differ by one command channel.

```python
from robophysics.diversity import TASKS, sample_task, simulate

normal, alternative = simulate("curved_pick", seed=42)
for run in (normal, alternative):
    print(run["physics"]["trial"], run["frames"][-1]["success"])
task = sample_task("door", seed=7)  # Complete configuration for robophysics.make
```

The [13 profiles](robophysics/diversity.py) vary payload position or initial
joint angle and applicable mass, inertia, damping, friction, spring, seal,
motor and bond properties. They are synthetic stress ranges. For example,
the curved pickup offsets the sphere up to 1 mm and varies the rim tolerance.
Each run keeps the sampled configuration under `physics.config`, each
command on its resulting frame and all intervening contact impulses.
Use `paired=False` for one lane. Goals are evaluated from the resulting
states. Either control can fail or succeed.

Across seeds 0–7 the [combined sweep](docs/physics-sweep.json) produced 104
distinct starts across 13 tasks and 83 pairs with different terminal outcomes.
The [fixed-start sweep](docs/dynamics-sweep.json) produced eight distinct
default pose histories per task from one reset per task. Counts compare
positions in metres and rotation entries rounded to six decimal places.
These are simulation checks, not policy or hardware results. Reproduce
with `python -m scripts.physics_sweep build/sweep.json --workers 4` and
add `--mode dynamics` for the fixed-start experiment. Use fresh output paths.

### Camera archives

Run this command from an [editable checkout](#installation-options) with a new
output filename. It records **64 episodes and 1,440 action transitions** across
[eight manipulation tasks](#run-a-manipulation-episode).

```sh
python -m scripts.record_robot_trials build/readme-episodes.zip --variants 3 --seed 42
```

Each task starts with two scripted trials from the same reset. Only one
control channel changes. In `tripod_pick`, for example, the comparison
keeps the third finger open while the other fingers and lift follow the
same commands. Omit `--variants 3` for just the 16 original episodes.
The three additional pairs per task vary the camera position, link mass
and inertia, and, where applicable, payload properties, stiffness and motor
parameters.

Read the instruction and match each image to the action taken from that view.

```python
import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np

with ZipFile("build/readme-episodes.zip") as archive:
    task = json.loads(archive.read("tripod_pick/task.json"))
    print(task["config"]["instruction"])
    height = task["state_names"].index("center.2")
    for trial in ("default", "comparison"):
        data = archive.read(f"tripod_pick/{trial}.npz")
        with np.load(BytesIO(data), allow_pickle=False) as episode:
            images = episode["rgb"][:-1]
            actions = episode["action"]
            final_mm = 1000 * episode["state"][-1, height]
            print(trial, images.shape, actions.shape, f"{final_mm:.1f} mm")
```

Each trial pairs 30 RGB frames with 30 four-channel actions. The ball
center finishes at **110.8 mm** with all three fingers closed and **30.0 mm**
with the third finger open. The target is 110 mm.

| File | How to use it |
| --- | --- |
| `manifest.json` | Find each episode by `folder` and `trial`. Check `final_success` because a randomized variant can change the outcome. Keep both trials in the same dataset split. |
| `task.json` in each folder | Read the instruction, sampled model, action bounds, units and camera calibration shared by the pair. |
| `default.npz` and `comparison.npz` | For N actions, `time_s`, `state`, `rgb`, `depth_m` and `instance` have N+1 samples including reset. Apply `action[t]` after observation t. Both `reward[t]` and `success[t]` describe observation t+1. |
| `<trial>_contacts.json` | Inspect contact events from every physics tick between consecutive observations. The reset entry is empty. |

Keep the privileged `physics.*` arrays separate from policy inputs. They
provide simulator state for analysis and supervision. See the
[recording guide](docs/tasks.md#record-matched-robot-episodes) for randomization
ranges and more examples.

## Detailed GPU rendering with RoboGraphics

[RoboGraphics](https://github.com/RoboGoGoGo/RoboGraphics) is an optional
renderer for RoboPhysics trajectories. These examples use the same joint
and body poses as the [manipulation tasks](#run-a-manipulation-episode).

| [**Cabinet door**](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/door.mp4) | [**Parallel gripper**](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/gripper.mp4) |
| --- | --- |
| [![A rotary probe pushes an oak door open](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/door.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/door.mp4) | [![Metal jaws with rubber pads close on a ball](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/gripper.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/62b32a4b912cae444a8b440d1fc74d03f0f26880/docs/gripper.mp4) |
| The probe contacts the panel. The frame, hinges and pull add visual detail. | The fingers follow their slide constraints. The markings on the fixed guide show their travel. |

To run the door simulation and render a camera sample, install RoboPhysics
first. The renderer builds from source with Python, Rust and Cargo and needs
a compatible graphics driver. See the [installation guide](https://github.com/RoboGoGoGo/RoboGraphics#install).

```sh
python -m pip install "robographics @ git+https://github.com/RoboGoGoGo/RoboGraphics.git@62b32a4b912cae444a8b440d1fc74d03f0f26880"
python -m robographics door --simulate --frame 16 --output door.npz
```

The output contains `rgb`, `depth`, `instance` and `normal` from one camera
pass. Visible details contribute to the camera data. Contact still uses
the original physics shapes, so the pull cannot be grasped in this demo.
RoboPhysics runs independently without loading graphics resources.

## Interactive 3D viewer

**RoboPhysics Studio** runs independently from a source checkout. Run
`make run` and open [localhost:8767](http://localhost:8767/). Use
`make run ARGS=--no-browser` on a headless host, `make foreground` for
terminal logs and `make stop` to stop the managed server. To use a
different port, set `PORT=8770` on each command. The launcher uses local
NumPy and Numba or prepares them in `runs/studio-env` if missing. The first
run of a material solver can take longer while Numba compiles its kernels.
Run `make check` to verify a gripper contact without opening a browser.

![Studio library with the quadruped push, Panda, SCARA and manipulation experiments](docs/studio-library.png)

Each library card shows a path-traced frame from a seed-42 simulation.
Open the card to replay the motion in WebGL, orbit the model or inspect the
underlying mesh. **Plane grid** switches from the workbench to a measurement
grid. The [frame index](robophysics/viewer_data/previews/frames.json) gives
the step used for each image. With RoboAssets in a sibling checkout, Blender
4.5 and Node.js, rebuild the cards in a fresh directory with
`python scripts/render_previews.py --out build/previews`.

| Electric drive | Stirrer | Fabric hammock |
| --- | --- | --- |
| ![Motor winding and output shaft](robophysics/viewer_data/previews/motor.jpg) | ![Crank and paddle above the tank](robophysics/viewer_data/previews/stir.jpg) | ![Fabric carrying a suspended load](robophysics/viewer_data/previews/hammock.jpg) |

The [laboratory models](https://github.com/RoboGoGoGo/RoboAssets/blob/main/docs/lab-models.md)
attach the visible hardware to the recorded links. Switch to the collision
view to see which surfaces participate in the simulation.

Explore 140 simulations across robots, manipulation, mechanisms, dynamics, electric
drives, vibrations, thermal systems, fluid systems, pneumatics, liquid,
fabric, grains, cables, elastic solids and viscoelasticity. Search by task,
control or sensor, filter by category and bookmark simulations in your browser.
Copy the library URL to reopen a filtered group, such as
[water and elastic solids](http://localhost:8767/#group=Liquid&signal=Stress)
or [temperature maps](http://localhost:8767/#group=Thermal&signal=Temperature+map).
Open [Parallel gripper](http://localhost:8767/scene/gripper)
and press **Play**. Select a sensor to plot it over time, then click the
chart to inspect a frame. The green band marks the goal tolerance. Use
**Space** to play or pause and the arrow keys to step when the page has focus.

![Parallel gripper with recorded contact forces and the left pad sensor](docs/viewer.png)

- **Signals** offers a second trial from the same reset. Try **Hold 0.1 N**
  in the gripper. The blue line shows the new reading. The dashed orange
  line shows the original at the same time. Select a different sensor to
  compare it or clear **Original** to hide the reference. **CSV** saves
  the inputs and all readings for both runs, including the starting state.
- **Controls** shows the input at the selected frame. The live editor can
  hold an input or change it once. For the gripper, **Change after** 8 steps
  switches from 0.1 N to 4 N. Clear the checkbox to apply the first value
  throughout. **Run simulation** always starts from the same reset.
- **Contacts** lists the forces. Choose **First contact** to jump to the
  first sample with a nonzero impulse. Red arrows show the direction on the
  first listed body. Values are the impulse from the last physics step
  divided by its duration. Touch sensors report the normal component. A
  short impact between control samples can be missed.
- **Collisions** shows meshes of the physical primitives. Use the body
  checkboxes in **Contacts** to hide or show individual shapes. The **Model**
  view adds illustrative housings and details to the recorded poses. These
  details do not affect simulation, camera observations or scores.

Try [Soft grasp](http://localhost:8767/scene/pinch). Choose **Grip with 0.2 N**
to reduce each finger from 0.75 N while holding lift speed at 0.35 m/s. Compare **Carriage
lift** with **Bottom clearance**. The fingers can rise while the cube stays
on the table.

In [Force feedback grip](http://localhost:8767/scene/forcehold), two flat
jaws squeeze a pad whose stress relaxes. **Hold a fixed gap** leaves the
pad on its support. Force feedback closes the gap another 1.90 mm and lifts
the pad 37.88 mm. Try the [other seven time-dependent experiments](docs/tasks.md#viscoelasticity)
or inspect the [grip comparison across materials and friction](docs/grip.md).

In [Soft pad air clamp](http://localhost:8767/scene/airclamp), air pressure
drives a plate into a rubber pad. Select **Stress** and watch the pressure
needle and the surface colors. After 300 ms the pad carries 5.05 N at
72% valve opening. **Try half input** reduces that to 3.07 N. The
[pneumatic experiments](docs/tasks.md#pneumatics) also cover a leaky
vacuum lift, a pump and the recoil of a falling mass.

In [Sliding vs bonded](http://localhost:8767/scene/squeeze), choose
**Stress** and press **Play**. Both pads compress by 15%. The one bonded
to both plates needs more force. The color scale in kPa stays fixed for
the run. Click **Peak von Mises stress** to plot the largest value across
all tetrahedra. The surface view colors each triangle by its adjacent
element. The [elastic study](docs/elastic-bodies.md) explains mesh effects.

![Sliding and bonded elastic cubes at the same compression](docs/studio-stress.png)

In [Thermal touch](http://localhost:8767/scene/heatprobe), two warm tips
give almost identical readings on different materials. The second pair,
initially 12 K cooler, separates them by 4.28 K in half a second. Choose
**Match tip temperatures** to see what information disappears. The
[touch study](docs/thermal-touch.md) tests the method with imperfect
contact. The [thermal experiments](docs/tasks.md#heat-transfer-and-actuation)
also use heat to bend a strip, squeeze a pin and open a circuit.

![Thermal touch with four probe readings and temperatures in kelvin](docs/studio-heatprobe.png)

In [Flexible servo arm](http://localhost:8767/scene/servo), select **Arm angle**
and **Remove speed feedback**. The command stays at 48°. The peak angle
rises from 49.02° to 83.18°. The motor drives the arm through a flexible
shaft. The yellow drive index follows the motor, while the split steel arm
and brass weight follow the load. The ring on the dial marks the target.
The 100 Hz trace reaches 83.14°. The solver records the 83.18° peak
between samples.

![Arm angle over time with speed feedback in orange and without feedback in blue](docs/studio-comparison.png)

In [Differential drive](http://localhost:8767/scene/differential),
drive both wheels at 3 V to travel straight, then try 2.1 V on the left
and 3.4 V on the right. [Drive experiments](docs/tasks.md#electric-drives)
also cover generator loads, a reaction wheel and energy recovery.

In [Tuned mass absorber](http://localhost:8767/scene/absorber), compare
the two carriages at 4 Hz. The gold mass reduces vibration of the teal
carriage by 96% over the final half-second. Change the drive to 3 Hz and
the same attachment increases vibration. The [vibration tests](docs/tasks.md#vibration-and-isolation)
cover both outcomes and track energy through the motion.

In [Suspended load](http://localhost:8767/scene/sag), apply 0.7 N at the
center of the cable. The two clips pull in opposite horizontal directions.
Compare **Sum of pin loads** with **Net upward support** to see how much
load a fixture carries even when the cable has settled.
[Route around a post](http://localhost:8767/scene/route) shows how tension
builds as both ends pass the obstacle.

In [Vibrating sieve](http://localhost:8767/scene/sieve), compare a 12 mm
stroke amplitude with a stationary screen. Count how many gold beads pass
through and check for large blue beads in the tray. In
[Hopper dosing](http://localhost:8767/scene/hopper), try dispensing
100 g by sliding a gate. [Grain dynamics](docs/grains.md) explains how the
tools exchange momentum with individual beads.

In [Water relay](http://localhost:8767/scene/relay), a 50 ms push on
one tool moves a second, passive slider through the water. In
[Opposing water jets](http://localhost:8767/scene/jetspin), watch
**Paddle rotation** and compare **Net water impulse** with **Angular
impulse**. Two offset jets can turn the paddle with very little net push.
The [liquid experiments](docs/tasks.md#liquid-impacts) include timestep
checks and explain where grid resolution affects the result.

In [Wet and dry beams](http://localhost:8767/scene/wetbeam), a 20 ms pulse
lifts two identical rubber beams. The one carrying 27 mL of water rises
12.57 mm less at the tip. Select **Stress** to see how the load travels
back to each clamp. Use **Try half input** to repeat at half the force.

![Water lifting off the rubber beam alongside the dry beam, with stress in kPa](docs/studio-wet.png)

[Weighing falling water](http://localhost:8767/scene/softscale) asks how
soon a robot can weigh a bouncing load. At 260 ms the **40 ms scale reading**
is just 7.34 g for 64 g of water. **Mass from motion** uses force and
displacement together to estimate 64.01 g. The [scale study](docs/sensors.md#weighing-falling-water)
shows what changes with sensor noise and timing errors.

In [Dam break](http://localhost:8767/scene/dam), watch a column of water
collapse. At 9.81 m/s², about 680 mL crosses into the right half by 0.32 s.
Try 3 m/s² and **Right half volume** drops to 227 mL at the same time. In
[Colliding jets](http://localhost:8767/scene/jets), reduce the inlet speed
from 1.6 to 1 m/s and watch **Center crest** fall from 152 to 53 mm.

[Wind curtain](http://localhost:8767/scene/curtain) and
[Rubber torsion](http://localhost:8767/scene/twist) show the moving mesh.
Use **Geometry** to hide the clips or clamp. These experiments and the
liquid scenes show a single recorded geometry view. See the
[experiment controls and limits](docs/tasks.md#material-and-multi-body-experiments).

In [Latched drawer](http://localhost:8767/scene/latch), the controller
presses a key before pulling. Try **Leave it latched** to remove the key
force while keeping the 2 N pull at the same time. Check **Catch engaged**
and **Travel**. The original 1 N key press allows the drawer to move 12 cm.

In [Uphill pump](http://localhost:8767/scene/pump), compare the supply
and receiver volumes as the shaft accelerates. In
[Gravity feed](http://localhost:8767/scene/tap), the upper tank drains
until the handle shuts. Both start with 250 mL. The water levels display
the simulated tank volumes.

Try [Drop onto scale](http://localhost:8767/scene/release) to compare
holding and releasing the same ball. The original run grips at 5 N for
0.4 seconds, then opens the jaws. Watch the load spike and settle near
0.981 N. Select **Keep gripping** to hold the effort at 5 N. The ball
stays in the jaws and the scale reads zero.

In [Ball collision](http://localhost:8767/scene/impact), step through
frames 33 and 34 to inspect contact between the balls. The replay samples
at 100 Hz to capture the brief impact.

In [Spring button](http://localhost:8767/scene/button), compare 1.2 N and
2.3 N. Both close the switch, but only 1.2 N reaches the 12 mm goal.
The [Ball pusher](http://localhost:8767/scene/push) overshoots its 22 cm
goal with 2 N. Choose **Push with 0.28 N** to reach 21.92 cm.

In [Vacuum pickup](http://localhost:8767/scene/vacuum_pick), hold the
lift target fixed and vent the cup. Watch the tool rise without the
parcel. [Self-centering vise](http://localhost:8767/scene/jaw_center) uses
one actuator to close two geared jaws around a free box.
[Motorized lift](http://localhost:8767/scene/motor_lift) records the
command, motor effort and platform motion separately.
[Compliant landing](http://localhost:8767/scene/soft_landing) measures
the transient force on a spring and damper pad.
In [Three-finger pickup](http://localhost:8767/scene/tripod_pick), open
the third finger and watch the ball roll away. Compare the force traces
with [Spherical vacuum pickup](http://localhost:8767/scene/curved_pick)
and inspect current and winding temperature in the
[Voltage-driven slider](http://localhost:8767/scene/coil_lift).
In [Breakable strip](http://localhost:8767/scene/snap_strip), press down
until the bond at the left anchor breaks.

[Download all 140 offline replays](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/replays.zip)
and open an extracted HTML file without a server. The file includes the
recorded frames and inputs for both trials. Each pair changes one input
channel and ends with one trial inside the goal band and one outside.

![Studio models of a soft grasp, motor, water relay, drawer, hammock and pneumatic cylinder](docs/studio-models.png)

**Model** fits RoboAssets hardware to the moving parts of the built-in scenes. Try
[Soft grasp](http://localhost:8767/scene/pinch) to follow the carriage
along its guides or [Water relay](http://localhost:8767/scene/relay) to
watch a wave reach the second float. WebGL 2 reconstructs a surface from
the water particles at each frame and approximates refraction using the
visible scene. It also adds [soft shadows and highlights](docs/studio-lighting.png),
wood grain and woven fabric. The simpler Canvas renderer shows water as
individual particles.

Use **Mesh** or **Collisions** to check contact against the original geometry.
**Stress** and **Temperature** also use the recorded mesh. The added hardware
and surface finishes are illustrative. They do not affect collisions, sensor
observations, or scores.

**Export actions** downloads one JSON array of control vectors. To run
those controls again, use **Controls → Import actions** in the same live
simulation. The local server computes the trajectory before playback.
You can also [install RoboPhysics](#install-and-run) and use the CLI to
open a scene or export a self-contained replay. Use the same task and seed
as the original run. Studio uses seed 42. Specify a fresh file for each export.

```sh
python -m robophysics.viewer door --seed 42
python -m robophysics.viewer gripper --seed 42 --actions actions.json --output grasp.html
python -m robophysics.viewer drawer --seed 42 --compare --output drawer.html
```

You can pass a [task JSON file](docs/tasks.md) in place of the example name.
Custom tasks use their own collision meshes and start with neutral controls
clipped to the allowed range unless you provide actions. For remote work,
use `--output` for an offline replay or `--no-browser --port 8767` for a
loopback server and forward that port.

## Run a manipulation episode

Push a spring-loaded door with a rotating robot probe. The command applies
torque to the robot joint. Contact between the tip and the panel turns the door.

```python
import robophysics

env = robophysics.make("door", terminate_on_success=True)
state, info = env.reset(seed=7)
print(env.spec["state_names"], env.spec["action_names"])
while True:
    state, reward, terminated, truncated, info = env.step([0.36])
    if terminated or truncated:
        break

frame = env.render()
print(info, frame.rgb.shape)  # success at 1.0 s, (120, 160, 3)
```

| Scene | Example action | What to measure |
| --- | --- | --- |
| [vacuum_pick](robophysics/tasks_data/vacuum_pick.json) | `[0.092, 50000]` m and Pa | Lift the parcel center to 105 mm |
| [jaw_center](robophysics/tasks_data/jaw_center.json) | `[0.034]` m | Bring the block within 1.5 mm of center |
| [motor_lift](robophysics/tasks_data/motor_lift.json) | `[0.111]` m | Lift the ball center to 148 mm |
| [soft_landing](robophysics/tasks_data/soft_landing.json) | `[0]` N for 11 steps, then `[-2.04]` N | Hold a pad load of 4 N |
| [tripod_pick](robophysics/tasks_data/tripod_pick.json) | `[0.012, 0.024, 0.024, 0.024]` m for 9 steps, then raise the first target to 0.095 m | Lift the ball center to 110 mm with three fingers |
| [curved_pick](robophysics/tasks_data/curved_pick.json) | `[0.09, 65000]` m and Pa | Lift the sphere center to 110 mm with suction |
| [coil_lift](robophysics/tasks_data/coil_lift.json) | `[1.92]` V | Move the slider 80 mm and track current and winding temperature |
| [snap_strip](robophysics/tasks_data/snap_strip.json) | `[0.07]` m | Press the strip until the left anchor bond breaks |
| [turret](robophysics/tasks_data/turret.json) | 0.12 N m at the base, add 2 N extension after 16 steps | Press the spring stop with 2 N |
| [latch](robophysics/tasks_data/latch.json) | `[1, 0]` N for 6 steps, then `[1, 2]` N | Release the catch and pull the drawer 12 cm |
| [catch](robophysics/tasks_data/catch.json) | `[3]` N | Catch a falling ball and support its 0.785 N weight |
| [gears](robophysics/tasks_data/gears.json) | `[0.16]` N m | Turn the small gear through −2 rad against a spring |
| [balance](robophysics/tasks_data/balance.json) | `[-0.23544]` N m | Level the beam under a 200 g load |
| [cart](robophysics/tasks_data/cart.json) | Drive with 2.1 N and leave the hinge unpowered | Swing the suspended load to 30° at 0.52 s |
| [launch](robophysics/tasks_data/launch.json) | `[4.05]` N | Launch the ball to 30 cm at 0.28 s |
| [fan](robophysics/tasks_data/fan.json) | `[0.03]` N m | Cool a block from 350 K to 320 K |
| [burner](robophysics/tasks_data/burner.json) | `[0.045]` N m | Meter fuel to heat a pan from 300 K to 308 K |
| [fridge](robophysics/tasks_data/fridge.json) | `[-0.4]` N m | Close the door and cool the chamber to 284 K |
| [pump](robophysics/tasks_data/pump.json) | `[0.084]` N m | Pump 100 mL up a 20 cm elevation difference |
| [tap](robophysics/tasks_data/tap.json) | `[0.02]` N m for 23 steps, then `[-0.02]` N m | Dispense 60 mL under gravity |
| [gantry](robophysics/tasks_data/gantry.json) | `[1, 0]` N for 15 steps, then `[1, 1.4]` N | Align the carriage and depress the key 14 mm |
| [press](robophysics/tasks_data/press.json) | `[0.024]` N m | Turn the screw until the scale reads 5 N |
| [conveyor](robophysics/tasks_data/conveyor.json) | `[0.04]` N m | Move a ball across five rollers to x = 9 cm |
| [pendulum](robophysics/tasks_data/pendulum.json) | `[0.17658]` N m | Hold a 200 g bob at 30° from vertical |
| [release](robophysics/tasks_data/release.json) | `[5]` N for 10 steps, then `[-1]` N | Weigh a 100 g ball after releasing it |
| [impact](robophysics/tasks_data/impact.json) | `[0.7]` N | Strike the first ball and track the second to x = 30 cm |
| [button](robophysics/tasks_data/button.json) | `[1.2]` N | Press a spring plunger 12 mm and observe the switch |
| [door](robophysics/tasks_data/door.json) | `[0.36]` N m | Door angle reaches 1.2 rad within 0.015 rad |
| [drawer](robophysics/tasks_data/drawer.json) | `[3.0]` N | Sliding probe moves the front 15 cm against friction |
| [gripper](robophysics/tasks_data/gripper.json) | `[4.0]` N | Geared fingers squeeze a ball. The left pad reads 2 N within 0.08 N |
| [push](robophysics/tasks_data/push.json) | `[2.0]` N | Ball crosses a target zone centered at 22 cm |
| [station](robophysics/tasks_data/station.json) | `[0.6]` N m to open | Watch the scale and reverse the drive to stop filling |

`make` also accepts a task dictionary or `TaskConfig`. Pass a one-dimensional
action in the units and bounds in `env.spec`. The reward is the negative
absolute error in the goal field. By default, success is measured at every
step, so you can see if the ball overshoots or the grip slips. Set
`terminate_on_success=True` to stop on the first hit. A time limit sets
`truncated`. Reset before stepping again after either end condition.
Unscored scenes return zero reward and `info["success"] = None`.

`env.render()` reads RGB, depth and instance IDs at the current step.
The single-environment API returns NumPy arrays. For parallel runs and
on-device actions use [the batch API](#compare-two-actions-in-python).

## Compare two actions in Python

The built-in `push` task has a sliding joint and an 80 g ball. Start two
copies of the scene. Leave the first joint idle and apply 2 N to the second
for 12 control intervals. The robot receives commands at 25 Hz and the
physics runs at 500 Hz, so this simulates 0.48 seconds.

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

camera = batch.camera("side", *task.camera_size)
frame = camera.render(lane=1)
print(frame.rgb.shape)                # (96, 128, 3)
```

Each row of the action array controls one world. The second ball is now
within 0.02 m of the 0.22 m target. Reward is the negative absolute error
in metres. Success describes the current sample, so a moving ball can
leave the target on a later step.

- `batch.action_names` and `batch.state_names` give the column order.
- `description` records the task, action bounds and units, camera shapes,
  package versions and model hashes.
- `batch.observe()` reads the current sample. `batch.reset()` restarts
  every world and its seeded sensor streams.
- Your loop decides when to stop. Use `task.max_steps` for the task's
  default horizon. Without a goal, reward is zero and success is `None`.

### Change the task

Both `push` and `station` ship as JSON. To test a heavier payload, double
the ball mass, save the task and build a fresh batch. Change the XML in
`model.robot.urdf` to try another robot. Match the controls and
observations to its joints.

```python
import json
from pathlib import Path

from robophysics.task_config import TaskConfig
from robophysics.tasks import example

config = example("push")
model = config["kwargs"]["scene"]["model"]
ball = next(obj for obj in model["objects"] if obj["name"] == "payload")
ball["params"]["mass"] = 0.16
Path("heavy.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

task = TaskConfig.from_dict(config)
batch, description = task.build(size=32, seed=7)
print(batch.action_names, description["action_semantics"])
```

The [push](robophysics/tasks_data/push.json) and [station](robophysics/tasks_data/station.json)
files include sensor channels, camera poses and goal tolerances. The
[scene format](docs/tasks.md#scene-format) describes supported objects
and the contact geometry accepted by the task loader.

## Build a machine

### Wire a button to a door latch

A button has a spring and separate press and release thresholds. Connect
its `pressed` signal to the door latch. Keep the door torque fixed at
1 N m and vary only the force on the button. Restoring the checkpoint
gives both attempts the same mechanical state.

```python
import json
from robophysics import objects

release = objects.button(position=(-0.2, 0, 0))
door = objects.door(release=release["pressed"])
cabinet = objects.join(release=release, door=door)
world = cabinet.world(dt=0.002)

push = world.key("release.key", "effort")
pull = world.key("door.panel", "effort")
angle = world.key("door.panel", "q")
start = json.dumps(world.state_dict(), allow_nan=False)

for force in (0.2, 1.0):
    world.restore(json.loads(start))
    state = world.step({push: force, pull: 1.0}, steps=250)
    print(force, round(state[angle], 3))
```

After half a second the weak press leaves the door at **0 radians**.
The stronger press releases the latch and the door opens to **0.808 radians**.
Controls persist until you change them or reset the world.

`objects.join` gives each part a name. Use `world.aliases` to find
components and `world.action_keys` to inspect controls. Other constructors
include drawers, parallel grippers, screw presses, conveyors, heaters,
faucets, pumps and scales. You can also connect individual springs,
switches, resistors and thermal masses with `robophysics.functional`.

### Run a robot with a powered tap and a scale

The filling station couples several physical processes in one control loop.

1. A rotary joint moves two fingers. One finger pushes the handle open
   and the other pushes it closed.
2. Lever travel opens a valve and closes a switch. A battery powers a
   motor that drives the pump. The winding heats up under load.
3. Water flows into a cup mounted on a spring scale. The extra weight
   compresses the spring.
4. Every 10 ms, the controller reads the joint encoders and scale motion.
   It estimates the water still arriving as the valve closes. The simulator
   tracks actual tank volume separately for evaluation.

Try restricting the line, draining the battery or removing the
contact probes. The same controller runs in all four cases.

```python
from robophysics.fill import dispense, make_station, scale_ml

for settings in ({}, {"aperture": 0.65}, {"charge": 0}, {"probes": False}):
    world = make_station(**settings)
    final = dispense(world, 80)
    volume = final[world.key("cup.tank", "volume")] * 1e6
    print(settings, round(scale_ml(final), 2), round(volume, 2))
```

| Change | Water delivered | What happened |
| --- | ---: | --- |
| Default station | 80.41 mL | The controller closed the tap using scale feedback. |
| Aperture multiplier 0.65 | 81.01 mL | The restricted line changed the fill rate. |
| Battery charge 0 C | 0 mL | The handle moved and the pump stayed off. |
| No finger probes | 0 mL | The arm moved without pushing the handle. |

This model tracks pressure and water inventory. It omits jet impact and
splashing. The controller assumes a tared scale and water at 1 g/mL.

Run `python -m robophysics.functional_examples` for a door, dispenser,
faucet and thermostat with control cases. See the [object constructors](docs/objects.md)
and [component equations and limits](docs/functional.md) for more ways to connect them.

### Dial controls, airflow and cooking heat

`robophysics.functional` supports these components in `World` and in compatible
`WorldBatch` networks. Press a physical switch or drive a hinge with torque to
change the circuit. Observe the results by component alias.

| Component | Coupling and observations |
| --- | --- |
| `Rheostat(a, b, resistance, handle, span)` | The series resistance `ohms` falls linearly from `resistance + span` to `resistance` as the handle travels. Current and dissipated heat use this resistance. |
| `Rotor(joint)` | An independent forward shaft wraps its angle at each revolution. Use limits starting at zero with at least two turns of headroom. Keep each step under one turn and use a separate bounded joint for a lead screw. |
| `Fan(joint, node, ambient, gain, drag, exchange)` | `flow` in m³/s follows absolute shaft speed. Shaft drag scales with speed squared. The target exchanges heat with a fixed bath at `flow × exchange` W/K. |
| `Burner(enable, handle, node, capacity, rating, efficiency)` | An energized resistor enables heating. Valve travel meters a finite energy store in joules. Read `fuel` remaining and `watts` delivered to the thermal mass. |

These are lumped models. Airflow applies to a selected thermal node. Burner power
is an energy balance without combustion chemistry or flame spread. The [control
tests](tests/test_power_controls.py) compare scalar and batched dynamics, check
fuel exhaustion and replay a checkpoint.

## Bring your own robot

The URDF reader supports fixed and floating bases. It reads fixed,
revolute, continuous and prismatic joints and uses each link's mass,
inertia and inertial frame.
The stepper rejects excessive efforts and applies damping, friction and joint bounds.
Joint commands follow the order in `robot.joint_names`.

This example loads the URDF embedded in the packaged push task. Replace
the loader call with `load_urdf("my_robot.urdf")` to read a local file.

```python
from xml.etree import ElementTree

import numpy as np
from robophysics.tasks import example
from robophysics.urdf import load_urdf

model = example("push")["kwargs"]["scene"]["model"]
robot = load_urdf(ElementTree.fromstring(model["robot"]["urdf"]))
q = np.clip(np.zeros_like(robot.effort), *robot.limits.T)
v = np.zeros_like(q)
for _ in range(50):
    q, v, hits = robot.step(q, v, 0.5 * robot.effort, 0.001)
print(robot.joint_names, q, v)
```

### Moving bases and closed chains

- For a mobile robot, use `robot = load_urdf(path, base_speed=(5.0, 10.0))`
  to cap linear and angular coordinate speeds in m/s and rad/s. The root
  needs positive mass and inertia. Six passive coordinates precede the joints.
- For unrestricted rotation, build `World(dt=0.001, **robot.world_options(free_root=True))`
  and read orientation from `arm.base_rotation`. The default Euler coordinates
  limit pitch to ±1.56 rad.
- Couple joints with URDF `<mimic>` or `JointCoupling`. Use `PointClosure`
  to join two link-local anchors or `DistanceClosure` to hold them a fixed
  distance apart. In task JSON, `robot.closures` identifies links by name.

See [articulated dynamics](docs/articulated-dynamics.md#transmissions-closures-and-moving-bases)
for initialization, coordinate order and constraint limits.

### Collision geometry

Use `bodies=` and `scene=` to add payloads and fixed geometry.
Collision spheres are supported directly. With
`approximate=True`, the reader encloses boxes and cylinders in chains of
spheres, which can cause early contact. Use `exact_boxes=True` to preserve
box faces. Pass `meshes={"package://arm/tip.obj": TriangleMesh.from_obj(path)}`
to resolve explicitly supplied URDF mesh filenames. Meshes require closed
convex components. Origin and positive XYZ scale apply before contact and
camera rendering. A `<capsule radius="..." length="..."/>` uses an
analytic round segment against spheres, other capsules, boxes and the
floor. Length excludes both caps. With `round_sides=16`, cylinders and
the capsule shells used for camera rendering and mesh contact use
inscribed triangular facets. Higher multiples of four reduce radial error.

For fast spheres, enable `continuous=True` in `World` to check for impacts
between steps. See [continuous sphere queries](docs/rigid-manipulation.md#continuous-sphere-queries)
for supported shapes and limits on rotation and multiple impacts.

For free-space trajectories, `joint_rollout` accepts an array of efforts
shaped `(batch, steps, joints)` and returns positions and velocities shaped
`(batch, steps, 2, joints)`. It handles limits and dry friction. Recheck
candidate motions with contacts in the scene before evaluating a grasp.
See [articulated dynamics](docs/articulated-dynamics.md) for the batched API
and the supported subset of MJCF.

## Grasping and contact

A measured contact pair can override friction for two sites without changing
how either interacts with other surfaces. In a JSON assembly, add
`"contact_pairs": [{"sites": ["body.0", "floor"], "friction": 0.65, "kinetic": 0.4, "transition": 0.02, "restitution": 0.3, "threshold": 0.15}]`
to `scene.model`. Order is immaterial. In Python, use
`surfaces={pair_key("body.0", "floor"): ContactPair(0.65, kinetic=0.4)}`
with `World`. Both helpers live in `robophysics.surfaces`.

The coefficient decays from static to kinetic with squared slip speed,
using `transition` in m/s. Other pairs retain geometric mixing. Rigid
contacts closing faster than `threshold` in m/s target the incoming normal
speed times the restitution coefficient on the first predicted contact
step. This can reverse velocity up to one step early. Refine the timestep
for precise impact times. For free spheres that rebound several times
in a tick, use [chronological impacts](docs/rigid-manipulation.md#repeated-sphere-impacts-within-a-tick)
by passing `max_impacts` to `World`. CPU and CUDA batches also retain the
timestamp of each impact. Compliant layers and suction under load keep
their own response without an added bounce.

![Two simulated Panda grippers follow the same path. The 12 N grip lifts the red block onto the blue target while the 0.5 N grip leaves it on the orange square.](docs/grip.gif)

**Same robot, same initial state, different grip force.** With 12 N commanded
per finger, the gripper lifts a 120 g block by 79.7 mm and moves it 110 mm
to the blue square. At 0.5 N the block stays on the table. The solver computes
the contact and friction forces at each step. The block remains a free body
throughout both trials.

For persistent loads in `World` or `WorldBatch`, set `warm_start=True` on the source world and use
[`step_adaptive` with a contact error budget](docs/world.md#inspecting-a-scalar-step).
The four-box [validation run](docs/validation-reliability.json) averaged
30.0 solver passes per tick with reuse and 209.4 from a cold start at the
same 0.1 mm/s residual limit. The world saves the impulses in checkpoints. In the [CUDA stack test](docs/validation-cuda-history.json), 1,024 worlds with varying masses averaged 4.94 passes with reuse and 64 without.

For low iteration budgets, pass the previous step's impacts back into `step_bodies`, `step_scene` or `step`. The solver matches nearby points on the same pair, damps the previous impulses and projects them into the current friction cone. The default starts each step from zero. Clear the history on resets, teleports, changes in ordering, time step or contact model. Keep history with your caller state for reproducible continuation.

```python
from robophysics.rigid import Body, step_bodies

stack = [Body(0.2, [0, 0, 0.025 + i*0.05], half_extents=[0.04, 0.04, 0.025])
         for i in range(4)]
hits = ()
for _ in range(180):
    hits = step_bodies(stack, 0.002, floor=0, iterations=6, previous_contacts=hits)
```

In [this four-box test](tests/test_persistent.py) mean absolute top height error over the last 100 steps fell from 0.265 mm to 0.107 mm with history. Summed mean body speed fell from 13.52 to 7.79 mm/s. These results depend on load, time step and solver settings. This option reuses impulses and recomputes contact geometry each step.

In a scalar robot scene, [adaptive contact groups](docs/world.md#inspecting-a-scalar-step)
let independent arms stop iterating as soon as their contacts converge.
The [64-joint gripper example](docs/validation.md#dense-contact-checks)
used 312 contact updates across 32 grippers. A shared payload or joint
transmission keeps the affected contacts in the same solve.

For robots with sphere collision geometry, set
[`contact_capacity` on a CUDA batch](docs/cuda.md#parallel-robot-contacts-on-cuda)
to detect contacts and solve independent groups on the GPU. In the
[32-world comparison](docs/validation-cuda-robots.json), each world used
64 solver rows for 2,544 possible pairs and matched the scalar solver's
contact update count. The [64-tick replay check](docs/validation.md#cuda)
also compares changing grip commands against the scalar solver.

The rigid solver handles spheres, boxes, convex solids and compound bodies.
It applies contact impulses for impact and Coulomb friction. Grasping
depends on the jaw geometry, grip force, friction and load. The default
Panda model checks the finger pads. Use `Panda(link_collisions=True)` for
additional arm, wrist, palm and finger collision probes.

For segmented objects built from local boxes, use `Solid.from_boxes`. Each
row gives a local center and half extents in metres. Keep the boxes disjoint
apart from shared boundaries because mass integrates over every piece.
`Body.from_solid` accepts the authored pose. The solver tracks the center of
mass and principal axes internally. Use `authored_pose()` to move the visual
mesh after contact.

```python
from robophysics.rigid import Body, step_bodies
from robophysics.solid import Solid

shape = Solid.from_boxes([[0, 0, .05], [0, .08, .2]],
                         [[.2, .1, .05], [.2, .02, .1]])
item = Body.from_solid(4, [1, 0, 0], shape)
item.apply_impulse([1, 0, 0], point=[1, .08, .25])
step_bodies([item], .002, floor=0)
origin, rotation = item.authored_pose()
```

Run this short lift test to compare the grips from the animation. Each
`advance` takes a tool position in metres and a signed force per finger
in newtons. Each call advances 20 physics steps of 2 ms.

```python
from robophysics.panda import Panda

env = Panda()
start = env.reset(xy=(0.32, -0.015), mass=0.12)
saved = env.snapshot()

for force in (12.0, 0.5):
    env.restore(saved)
    for height, grip, count in [(0.385, -6.0, 15), (0.385, force, 9), (0.465, force, 12)]:
        for _ in range(count):
            obs, efforts = env.advance([0.32, -0.015, height, grip])
    lift_mm = 1000 * (obs["object"][2] - start["object"][2])
    print(force, round(lift_mm, 1), obs["forces"])
```

`obs["forces"]` gives the left and right pad loads on the block, table
support on the block and table load on the pads. `efforts` records the
nine joint efforts at every physics step. Use the same snapshot to test
another control sequence or replay the recorded efforts.

To render the full transfer and release from a **source checkout**, use
Python 3.12 and run the following commands. Pillow encodes the GIF. RoboPhysics computes the
motion and renders the camera views.

```sh
python -m pip install -e '.[panda]' 'Pillow>=10.1'
python -m scripts.grip_demo grip.gif
```

The [demo source](scripts/grip_demo.py) uses the trajectory in the
[grasp regression test](tests/test_panda.py). For compliant pads, gears,
moving fixtures, self-contact and static scenes, see [rigid manipulation](docs/rigid-manipulation.md).

### Interacting doors and temperature control

Enable `fixture_contacts=True` in a scalar `World` to let a sliding drawer
push a hinged door. Contacts report both fixture indices. This option
defaults to off and excludes static walls and liquid.

A `HeatPump` draws electrical work from a dedicated resistor in a `Circuit`.
Its `watts` field measures heat extracted per second from the cold node.
The hot node receives the extracted heat and electrical work. A fixed
temperature bath can replace that node. `Vent` interpolates heat conductance
between the two joint stops. This example uses kelvin, watts and joules.

```python
from robophysics.functional import Battery, Circuit, HeatPump, Machine, Resistor, ThermalMass
from robophysics.world import World

cold = ThermalMass(1500, temperature=285)
load = Resistor("+", "-", 6)
pump = HeatPump(load, cold, 295.15, cop=2)
circuit = Circuit(Battery(24, 36000, 0.02), load)
world = World(Machine(circuit, pump), dt=0.1, aliases={"inside": cold})
print(world.step(steps=10)[world.key("inside", "temperature")])
```

`WorldBatch` supports heat pumps and independent vented nodes. Use scalar
`World` when a vented node also conducts to another dynamic thermal mass.
These models use fixed coefficients and a lumped temperature per node.

## Sensors and cameras

A `SensorSuite` steps the simulation at a fixed sampling interval. Combine
encoders with touch, wrench, load, pressure and electrical measurements.
Apply gain, bias, clipping, noise, quantization and delay per channel.

```python
from robophysics.fill import make_station
from robophysics.sensors import LoadCell, Sensor, SensorSuite, Touch

world = make_station()
sensors = SensorSuite(world, {
    "angle": "arm.q",
    "handle_N": Touch("tap.handle"),
    "mass_g": Sensor(LoadCell("platform.spring"), gain=1000 / 9.81,
                     noise=0.1, resolution=0.1, delay=2),
    "motor_A": "drive.coil.current",
}, stride=5, seed=7)

for _ in range(15):
    sample = sensors.step({"arm.effort": [0.2]})
print(sample)
```

With a 2 ms physics step, a stride of five gives one sample every 10 ms.
The load cell lags by two samples, or 20 ms. Contact channels measure
the most recent physics step. Use stride one for short impacts.
Checkpoint the suite to preserve delayed samples and seeded noise.

Use `env.render(lighting="studio")` for soft shadows and material highlights.
[Compare the two lighting modes on Panda](docs/sensors.md#studio-lighting-for-camera-frames).
The native CPU renderer returns three aligned arrays on demand.

| Channel | Shape and dtype | Meaning |
| --- | --- | --- |
| `frame.rgb` | H × W × 3, uint8 | Shaded color |
| `frame.depth` | H × W, float32 | Distance along the optical axis in metres |
| `frame.instance` | H × W, uint16 | Object or component ID |

Render a selected lane between steps, as in the [push example](#compare-two-actions-in-python).
Background depth and ID are zero. `WorldCamera` shows the contact geometry,
including spherical robot probes. `PandaCamera` draws procedural link
surfaces. A tank inventory has no visible water surface. See
[sensors and cameras](docs/sensors.md) for calibration and 3D unprojection.

## Batch simulation and CUDA

`CudaBoxes.transforms()` packs world-space poses into a contiguous CUDA tensor of shape `(N, 4, 4)`. Use `boxes.transforms(out=poses)` to reuse output storage with matching dtype, shape and device. The first three rows contain the rotation and translation, and the final row is `[0, 0, 0, 1]`.

Use `World` for one scene, `WorldBatch` to branch that world into many
lanes, and `TaskConfig.build` when you already have a JSON task with actions,
observations and a goal. A batch shares the topology and timestep. Each lane
can have its own [mass, inertia and friction](docs/cuda.md#vary-physics-within-a-batch), dynamic state and controls.
For rigid scenes, [adaptive batch steps](docs/world.md#batch-functional-worlds-on-cpu-or-cuda)
check contact errors in every world and increase the pass count as needed on CPU or CUDA.

```python
import numpy as np
from robophysics.functional_examples import make_dispenser
from robophysics.world import World
from robophysics.world_batch import WorldBatch

world = World(make_dispenser(), dt=0.002)
batch = WorldBatch(world, 4096, device="cpu")
force = np.arange(batch.size) % 2
result = batch.step({"fixture.0.effort": force}, steps=500)
print((result["tank.1.volume"][:4] * 1e6).round(2).tolist())
```

The alternating 0 N and 1 N commands deliver approximately
`[0.0, 87.61, 0.0, 87.61]` mL in the first four worlds.

On Linux with a supported NVIDIA GPU and driver, install the CUDA extra.

```sh
python -m pip install "robophysics[cuda] @ git+https://github.com/RoboGoGoGo/RoboPhysics.git"
python -m robophysics.fill --device cuda
```

In the example above, change `device="cpu"` to `device="cuda"` and call
`batch.capture()` once before stepping to capture a CUDA graph. Results
are PyTorch tensors on the device. Use `.cpu().numpy()` before applying
NumPy formatting. For JSON tasks, set `config["kwargs"]["device"] = "cuda"`
before constructing the task. Task batches capture the graph automatically.

| Feature | Single world | Batched worlds on CPU or CUDA |
| --- | --- | --- |
| Robot joints and mechanisms | Hinges, slides, gears, latches, lead screws | Same mechanisms with sphere, box, capsule and convex link probes |
| Free bodies | Spheres, boxes, convex and compound bodies | Spheres, boxes, convex and compound bodies |
| Static geometry | Floor, primitives and triangle meshes | Floor, spheres, boxes and triangle surfaces |
| Circuits | General resistive networks | Parallel series paths with up to one switch per path |
| Checkpoints | `world.state_dict()` and `world.restore()` | One model-bound checkpoint per lane, selective reset |

For large rigid, elastic or liquid batches, use the [specialized CUDA solvers](docs/cuda.md).
For locally interacting spheres, [set a pair budget](docs/cuda.md#sparse-sphere-contacts)
to avoid allocating every possible pair on the GPU.
For example, `CudaBoxes` advances one free box per world against a plane and
prescribed probes. Dense [WorldBatch](docs/world.md#batch-functional-worlds-on-cpu-or-cuda)
contact work grows quadratically with the number of free spheres in a world.

## Materials and fluids

[Run a robot, a deformable pad and water in one World](docs/world.md#robots-deformable-materials-and-liquid).
Pass named sheets or soft solids in `materials` and a particle grid in
`liquid`. A single `world.step()` advances them together with the robot
and rigid contacts. Read the impulses on the tool and the material
separately, or restore the whole scene to compare another command.
On CPU, [press a soft block against a table](docs/world.md#pressing-a-pad-on-a-table)
with a flat robot tool and read the forces on both surfaces. Sheets and
soft solids support contact with spheres, oriented boxes and [triangle meshes](docs/world.md#mesh-tools-and-supports),
including open or concave surfaces mounted on robot links. [Moving machinery and robot tools](docs/world.md#moving-machinery-and-water)
can transfer forces to water. Use explicit [material pairs](docs/world.md#contact-between-deformable-objects)
for sliding and impact between two deformable surfaces.

The [elastic body study](docs/elastic-bodies.md) compares grip forces under
sliding and bonded contact and checks beam bending and vibration against
mesh resolution. Two models with the same initial stiffness needed 10.54 N
and 16.51 N to compress a simulated 40 mm cube by 30%.

Choose the solver based on what needs to move or deform. A tank and a
load cell are enough to test when a pump should shut off. To study how a
tool pushes through water, use the free-surface solver and measure the
reaction impulse on the tool.

| Model | Method | Scope |
| --- | --- | --- |
| [`Oscillator`](docs/oscillator.md) | Coupled vibration and inductive drives | Modal and frequency response, transients, electrical work and dissipation. |
| [`Pneumatic`](docs/pneumatics.md) | Ideal gas chambers, valves and pistons | Air flow, heat transfer, compression work and end stops. |
| [`Slab`](docs/conduction.md) | Layered heat conduction | Heat flux, thermal contact, tip temperature and strip bending. |
| [`Cable`](docs/deformable-materials.md#elastic-cables) | Compliant line segments with bending and stretch | Driven pins, payloads, guide contact and support tension. |
| [`Grains`](docs/grains.md) | Compliant sphere contacts with friction and spin | Dry grains of different sizes, translating tools and measured reaction impulses. |
| [`BondedMaterial`](docs/world.md#bonded-materials) | A network of nodes and bonds. Yield changes the rest length and tensile fracture permanently breaks a bond. | Optional particle contact, spherical probes, floor, soft surfaces and water. |
| `SoftBody` | Tetrahedral elements with neo-Hookean, Gent or Blatz–Ko elasticity | [Articulated pads and moving planes](docs/deformable-materials.md#robot-and-platen-contact), pins and floor contact. Optional [tetrahedral fracture](docs/deformable-materials.md#tetrahedral-fracture) on CPU and CUDA. |
| [`Maxwell`](docs/deformable-materials.md#stress-relaxation-and-material-loss) | Time-dependent branches on a `SoftBody` | Stress relaxation, creep and dissipated energy on CPU or CUDA. |
| `Sheet` | Triangle mesh with stretch and bending constraints | Cloth, permanent folds, layer friction and robot contact. No tearing. |
| `Current` | Prescribed velocity, drag and buoyancy | Loads on a sheet in moving air or water. |
| `Fluid` | 3D lattice Boltzmann grid | Single-phase periodic flow with sheet coupling. |
| `Liquid` | Particle and grid transfers using APIC | Moving free surfaces, pressure, viscosity and [loads on elastic solids](docs/fluids.md#water-and-elastic-solids). |

Here a spherical tool moving along positive x meets a small block of
water. The tool receives a negative x impulse. The check compares it with
the momentum gained by the water over one step with gravity disabled.

```python
import numpy as np
from robophysics.liquid import Boundary, Liquid

points = 0.04 + np.indices((3, 3, 3)).reshape(3, -1).T * 0.005
water = Liquid(points, 0.005**3, cells=(12, 12, 12), dx=0.01)
tool = Boundary(center=(0.02, 0.045, 0.045), radius=0.025, velocity=(0.2, 0, 0))
impulse = water.step(0.0002, gravity=(0, 0, 0), boundaries=[tool])[0]
print(impulse)
np.testing.assert_allclose(water.mass * water.v.mean(axis=0), -impulse, atol=1e-14)
```

This is a momentum check. For a material prediction, refine both the mesh
and timestep and compare with measurements. The [solid and sheet](docs/deformable-materials.md)
and [fluid](docs/fluids.md) guides include convergence studies and material parameters.

For a continuous inlet, call `water.emit([[0.04, 0.04, 0.1]], velocity=(0, 0, -0.8))` between CPU steps. Supply tank-local coordinates in metres and velocity in m/s, either shared or per new particle. The returned slice indexes the new rows. Each particle adds `water.density * water.volume` kg and carries the specified momentum. Keep fractional volume at the source until it can emit another particle. Reacquire array views after emission. The tank grid stays fixed.

## Performance

The amount of simulated work per step varies with the model. These
recorded runs show the difference between batching a contact-free
dispenser and controlling a robot with contact and sensor feedback.

**Contact-free dispenser** · Median world-steps per second. One world-step
advances one dispenser by 2 ms. Each world receives one control update
for 500 physics steps.

| Independent worlds | CPU · i9-12900K | CUDA · RTX A6000 | Timed repetitions |
| ---: | ---: | ---: | ---: |
| 4,096 | 10.41 million | 10.82 million | 5 |
| 65,536 | 5.08 million | 104.73 million | 3 |

**Robot with a powered tap** · Elapsed time for 1,400 physics steps and
280 feedback updates per world, including contact and sensor sampling.

| Device | Independent worlds | Recorded elapsed time |
| --- | ---: | ---: |
| CPU · i9-12900K | 128 | 2.35 s |
| CUDA · RTX A6000 | 4,096 | 5.71 s |

The second table uses different batch sizes. Both benchmarks exclude
initialization, compilation, graph capture and rendering. Workload,
precision, batch size and hardware affect the results. To measure your
system, run the CPU commands from a checkout with `[fast]` installed.
The GPU commands also need `[cuda]`.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.worlds --worlds 4096
OPENBLAS_NUM_THREADS=1 python -m benchmarks.fill --worlds 128
python -m benchmarks.worlds --worlds 65536 --repeats 3 --device cuda
python -m benchmarks.fill --worlds 4096 --device cuda
```

Each benchmark checks the result against scalar simulation. The
[benchmark notes](docs/world.md#contact-free-throughput-measurements)
explain which operations are timed. [CUDA solver results](docs/cuda.md)
cover rigid contact, elastic solids, particle liquids and periodic flow.

### Three-finger pickup on CUDA

[`WorldBatch.rollout`](docs/world.md#time-major-controls) takes controls in
time order and records selected state fields. In this benchmark half the
worlds keep one finger open. The benchmark checks the final ball height
in every world.

| Independent worlds on RTX A6000 | Tensor solver, world-steps/s | Fused Triton solver, world-steps/s |
| ---: | ---: | ---: |
| 128 | 3,461 | 22,113 |
| 1,024 | 19,164 | 94,413 |

These aggregate rates include control validation, physics and three state
traces after warmup and graph capture. They exclude camera rendering,
sensor postprocessing and file writes.

```sh
python -m benchmarks.robot_batch --device cuda --worlds 128 1024
python -m benchmarks.robot_batch --device cuda --worlds 128 1024 --fused
```

Use `WorldBatch(..., device="cuda", fused=True)` to opt in. The tensor
solver handles systems with more than 32 velocities, unsupported joint
limit layouts, dry joint friction, bilateral constraints or compliant
spin patches.

## Accuracy and limits

Run the 15 core checks from a checkout with `[fast]` installed. They cover free fall,
pendulums, impact, friction, rolling, stacking, grasping, rotation,
joint dynamics, step refinement, motors, pressure, circuits, conservation
and shear waves. The quick suite shortens the longer trials.

```sh
python -m unittest discover -s tests
python -m benchmarks.validation --quick --output build/quick.json
python -m benchmarks.validation --output build/core.json
```

Use [`world.diagnostics()`](docs/world.md#inspecting-a-scalar-step) to check
rigid overlap, contact convergence, joint alignment and mechanical energy
changes. `world.step_adaptive(max_contact_error=1e-4, max_iterations=512)`
lets the solver continue a rigid contact solve before refining the timestep.
Run `python -m benchmarks.validation --groups reliability` to repeat the
[rebound, stack and transmission tests](docs/validation.md#integration-and-contact-convergence).

The [mixed physics checks](docs/validation.md#mixed-physics-checks) cover
deformable impacts, pressing a soft block, robot and machine contact with
water, adaptive stepping and fracture. The CUDA checks compare each lane of a
[mixed batch](docs/cuda.md#particles-and-soft-solids-on-cuda) with a scalar
world for both a breaking particle bond and a robot pressing a soft solid.

The [hardware checks](docs/validation.md#held-out-robot-and-rubber-measurements)
compare simulated clamp forces with rubber measurements and replay three
held-out pendulum recordings. The fitted joint predicts two controllers
within the stated error targets. It misses those targets on energy shaping.

The archived [CPU](docs/validation-cpu.json) and [CUDA](docs/validation-cuda.json)
reports at [fd0cc0a](https://github.com/RoboGoGoGo/RoboPhysics/commit/fd0cc0a804c73fb9b106958165e1f2ca13781a34)
record **23 passes and one warning** across 24 cases. These are results
for the models and settings in those reports.

| Check | Recorded result |
| --- | --- |
| Free fall over 0.8 s | Peak position error fell from 15.70 to 3.92 mm when the timestep fell from 4 to 1 ms. |
| Three-box stack over 2 s | Peak displacement was 0.064 mm with 64 contact iterations per step. |
| Electrical and fluid accounting over 100,000 steps | Peak energy imbalance was 1.84 × 10⁻¹⁰ J and water mass drift was 1.42 × 10⁻¹⁴ kg. |
| CPU and CUDA station comparison | All 512 stations agreed on switch state at every sampled time. |

**Where the solvers disagree.** At a 1 ms timestep, rolling sphere spin
differed from MuJoCo by up to 6.06 rad/s, above the 5 rad/s limit.
At 0.5 ms the difference fell to 3.37 rad/s. The archived run fails
the stricter `--strict` criterion. For contact-sensitive tasks, repeat
the experiment with a shorter timestep and more solver iterations.

**Comparisons with physical measurements.** These tests use held-out
observations to assess particular model parameters.

| Dataset | Evaluation | Recorded error |
| --- | --- | --- |
| [DFKI pendulum](docs/calibration.md#measured-revolute-joint) | Fit hinge parameters on the iLQR record and predict angles 200 ms ahead on two held-out torque records | 0.02863 rad RMS for direct collocation and 0.02697 rad RMS for DDP |
| [TCLab heater](docs/functional.md#reliability-checks) | Fit 200 readings and predict the next 401 | 0.652 K RMS |
| [Treloar rubber](docs/deformable-materials.md#measured-rubber-stress) | Fit uniaxial stress and predict biaxial and planar stress | 0.890 and 0.367 MPa RMS |
| [Ten elastomers at 25% compression](docs/relaxation.md) | Predict retained stress over the last two hours of a three-hour hold | 0.085 percentage points mean absolute error with a one-hour fit per material, 5.87 with transfer from the other nine |
| [Martin and Moyce liquid fronts](docs/fluids.md#comparison-with-measured-liquid-fronts) | Double the column width with fixed drag and cells per width | 8.36% mean absolute relative error |

Run `python -m benchmarks.measured_hinge` to reproduce the pendulum check.
Each prediction window starts from a measured state. The results cover
short motions of one unloaded hinge.

These checks give no guarantee of physical robot performance. Calibrate
the model against your equipment before relying on predicted forces,
grip thresholds or fill volumes. The [validation instructions](docs/validation.md)
include data sources, tolerances and optional MuJoCo and PyBullet runs.

## Record and replay experiments

Use the [standalone recorder](#generate-robot-training-data) to export
paired trials directly from RoboPhysics. For single-episode recording
and replay, two optional applications read the same task JSON.
Create `push.json` once and choose either workflow below.
Use Python 3.12, Git and fresh output directories. Each application
installs its pinned RoboPhysics revision.

```python
import json
from pathlib import Path
from robophysics.tasks import example

Path("push.json").write_text(json.dumps(example("push"), indent=2), encoding="utf-8")
```

### RoboGoGoGo

Record one episode with observations and actions, then replay its ZIP file.
The default random policy can miss the goal even when replay verifies.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboGoGoGo.git"
robogogogo run --config push.json --seed 0 --output runs/push
robogogogo physics replay runs/push/task-000-seed-0.zip
```

### RoboScenario

Collect 32 worlds with images from lane 1 and replay the recorded batch.
Look for `"verified": true` in the replay output.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboScenario.git"
python -m roboscenario physics collect runs/batch --config push.json --worlds 32 --camera-lane 1
python -m roboscenario physics replay runs/batch
```

For exact replay, keep the scene, seed, input sequence, device, solver
settings and software versions together. Across devices, compare
numerical tolerances and discrete events separately.

### Check training inputs with RoboPolicy

From a RoboPhysics checkout with RoboGoGoGo and RoboScenario installed as
above, run the [gripper data check](scripts/manipulation_pipeline.py) in a
fresh output directory. This optional step installs the learner and PyTorch.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPolicy.git"
python -m scripts.manipulation_pipeline runs/gripper-check
```

The script records two successful squeezes and two idle failures. It verifies
each replay and compares timestamps, RGB, sensor readings, rewards and
outcomes across the two recorders. It writes interactive HTML replays and
checks the exact images, states and actions loaded by RoboPolicy. The
failures stay on disk and are excluded from the demonstration tensors.
Both splits use the same physical layout. This checks data handling only.

## Render the videos

### Side-by-side recordings

The [grip and tap comparisons](#compare-two-runs) use the recorded poses, surface vertices and measurements in `docs/replays.zip`. From a checkout with Python 3, Node.js, Chromium with WebGL 2 and FFmpeg with H.264 and WebP support, run the following commands. Set `CHROMIUM_PATH` if using an existing Chromium executable instead of the Playwright download.

```sh
npm install --prefix build/media playwright-core
build/media/node_modules/.bin/playwright-core install chromium
NODE_PATH="$PWD/build/media/node_modules" node scripts/compare_replays.cjs
```

The script writes MP4s, animated WebP previews and individual frames to `build/comparisons/`. It displays eight recorded frames per second and holds the last frame for inspection. The simulated clock advances 10 ms per grip frame and 50 ms per tap frame.

### Scene gallery

Run `node scripts/scene_gallery.cjs` to rebuild the [image index](docs/gallery.md) from the packaged model names, groups and preview steps. Use `--check` to verify that the images, task files and index agree. To verify the underlying asset export, run `python scripts/sync_assets.py --check` with the [matching RoboAssets checkout](https://github.com/RoboGoGoGo/RoboAssets/tree/0ceec1d08b4c622f3e4bfb0c968c4399449a1123) importable. The [rendering guide](https://github.com/RoboGoGoGo/RoboAssets/blob/main/docs/lab-models.md#export-and-render) explains how to render a recorded frame.

### Ten-clip reel

From the [repository checkout](#installation-options), use Python 3.12 and
run the [gallery scripts](scripts/gallery) on the CPU. Pillow and
`imageio-ffmpeg` are only needed to produce the media.

```sh
python -m pip install -e '.[panda]' 'Pillow>=10.1' imageio-ffmpeg
python -m scripts.gallery
```

This writes the reel, ten 1152 × 648 MP4s and looping WebP previews to
`build/gallery/`. To render individual experiments, pass their names.

```sh
python -m scripts.gallery friction dominoes --out build/contact
python -m scripts.gallery --help
```

Try changing the three friction coefficients in
[`friction()`](scripts/gallery/mechanics.py). The script compares each
stopping distance with `v² / (2 μ g)` to within 2 mm. Keep the coefficients
high enough for the blocks to stop during the 0.8 s simulation.

## Contributing

Bug reports, examples, models and measurements are welcome. To
[report a problem](https://github.com/RoboGoGoGo/RoboPhysics/issues),
include a small script or task JSON, expected and observed behavior,
package versions and the first step where results diverge. For a physics
discrepancy include the units, timestep, seed and device.

To contribute a fix, make a branch from `main`, add a regression test
where practical and run the [local checks](#accuracy-and-limits).
Include the commands and results in your pull request.

[Contributor guide](CONTRIBUTING.md) · [Full documentation index](docs/README.md) · [More examples](docs/examples.md)

## License

RoboPhysics is distributed under the [Apache License 2.0](LICENSE).
The [built-in Panda model](robophysics/_panda_model.py) uses numeric parameters
from robosuite 1.5.2. See the [robosuite MIT license](LICENSE-robosuite.txt).

## Licensing of original work

Original software is available under [Apache-2.0](LICENSE); original
documentation and media are available under [CC BY 4.0](LICENSE-CONTENT).
See [LICENSING.md](LICENSING.md) for scope, existing licenses and third-party
exceptions.

### Sampling a mounted camera

Define a local lens with `robophysics.camera.Pinhole`. Call
`lens.calibration(parent_to_world)` with the rigid transform of its mount at
each simulation sample. The result contains pixel intrinsics and a metric
camera-to-world pose with axes right, down and forward. Omit the parent for a
fixed world view. `camera_ticks(steps, control_hz, camera_hz)` from the same
module returns the nearest simulation ticks, including reset and the final
state. Use the actual tick divided by the control rate for each timestamp.

For an instantaneous 2D LiDAR scan call
`robophysics.lidar.scan(scene, sensor_to_world, beams=360)` on a StaticScene
of the current surroundings. Exclude the sensor carrier. Beam zero points
along sensor +X and positive angles turn towards +Y. Missing ranges are
positive infinity. The second return contains evaluation-only shape indices
with −1 for misses. A surface inside the minimum range blocks farther hits.
